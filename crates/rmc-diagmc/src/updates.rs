use std::sync::Arc;

use nalgebra::Vector3;
use num_complex::Complex64;
use rand::rand_core::Infallible;
use rand::{Rng, RngExt, TryRng};
use rmc_core::Result;
use rmc_core::dispatch_update;
use rmc_core::mc::{Update, WeightedUpdate, WeightedUpdateSet};
use rmc_core::random::{exponential_pdf_bounded, exponential_sample_bounded};

use crate::diagram::Diagram;
use crate::model::Model;
use crate::weight;

/// Minimum τ separation accepted between any two vertices (10·ε, matching
/// `rmc_frohlich::physics::DELTA_TAU_LIMIT`). Strict τ ordering is
/// load-bearing for the diagram bookkeeping and for the flat/GPU engines'
/// list walks; proposals closer than this to an existing vertex are rejected
/// as impossible in the slotmap engine, the flat spec, and the kernel alike.
pub const DELTA_TAU_LIMIT: f64 = 10.0 * f64::EPSILON;

#[derive(Clone)]
pub struct AddPhonon {
    model: Arc<dyn Model>,
    proposal: Option<AddProposal>,
    phase_change: Complex64,
    new_g: Vec<Complex64>,
}

#[derive(Clone, Copy)]
struct AddProposal {
    tau1: f64,
    tau2: f64,
    q: Vector3<f64>,
    branch: usize,
    ratio: weight::LocalRatio,
}

impl AddPhonon {
    pub fn new(model: Arc<dyn Model>) -> Self {
        Self {
            model,
            proposal: None,
            phase_change: Complex64::new(1.0, 0.0),
            new_g: Vec::new(),
        }
    }

    pub fn phase_change(&self) -> Complex64 {
        self.phase_change
    }
}

impl Update<Diagram> for AddPhonon {
    fn attempt<R: Rng + ?Sized>(&mut self, diagram: &mut Diagram, rng: &mut R) -> f64 {
        self.proposal = None;
        if diagram.order >= diagram.max_order || diagram.tau() <= 2.0 * f64::EPSILON {
            return -1.0;
        }

        let (q, branch, q_pdf) = self.model.propose_phonon(&mut RngAdapter(rng));
        debug_assert!(branch < self.model.n_branches());
        debug_assert!(
            (q_pdf - self.model.propose_phonon_pdf(q, branch)).abs() <= 1.0e-10 * q_pdf.max(1.0)
        );
        if !q_pdf.is_finite() || q_pdf <= 0.0 {
            return -1.0;
        }

        let tau1 = rng.random::<f64>() * diagram.tau();
        let segment1 = weight::segment_at(diagram, tau1);
        if tau1 - diagram.v(segment1).tau < DELTA_TAU_LIMIT
            || diagram.v(segment1 + 1).tau - tau1 < DELTA_TAU_LIMIT
        {
            return -1.0;
        }
        let p = diagram.v(segment1).p_out;
        let lambda = decay_rate(self.model.as_ref(), p, q, branch);
        let tau2 = exponential_sample_bounded(rng.random(), lambda, tau1, diagram.tau());
        if tau2 - tau1 < DELTA_TAU_LIMIT {
            return -1.0;
        }
        let segment2 = weight::segment_at(diagram, tau2);
        if tau2 - diagram.v(segment2).tau < DELTA_TAU_LIMIT
            || diagram.v(segment2 + 1).tau - tau2 < DELTA_TAU_LIMIT
        {
            return -1.0;
        }
        let tau_pdf = time_proposal_pdf(diagram.tau(), tau1, tau2, lambda);
        let proposal_pdf = (diagram.order + 1) as f64 * q_pdf * tau_pdf;

        // Delayed acceptance: `first` is the acceptance ratio with the
        // model's estimate in place of every vertex amplitude. Rejecting on
        // it here costs no vertex evaluation; a survivor is accepted with
        // min(1, true ratio / first), which keeps detailed balance because
        // the removal of the same arc uses exactly 1/first.
        let mut first = 1.0;
        if let Some(estimate) = self.model.arc_weight_estimate(q, branch) {
            debug_assert!(estimate > 0.0 && estimate.is_finite());
            let model = self.model.as_ref();
            let log = weight::insert_arc_propagators(diagram, model, tau1, tau2, q, branch);
            first = estimate * log.exp() / proposal_pdf;
            if rng.random::<f64>() >= first {
                return 0.0;
            }
        }

        let ratio = weight::insert_arc_ratio(
            diagram,
            self.model.as_ref(),
            tau1,
            tau2,
            q,
            branch,
            &mut self.new_g,
        );
        self.phase_change = ratio.phase;
        self.proposal = Some(AddProposal {
            tau1,
            tau2,
            q,
            branch,
            ratio,
        });
        ratio.modulus() / proposal_pdf / first
    }

    fn accept(&mut self, diagram: &mut Diagram) {
        let proposal = self.proposal.take().expect("accepted move has a proposal");
        let (left, right) =
            diagram.insert_arc(proposal.tau1, proposal.tau2, proposal.q, proposal.branch);
        debug_assert_eq!(self.new_g.len(), right - left + 1);
        for (vertex, &g) in diagram.vertices[left..=right].iter_mut().zip(&self.new_g) {
            vertex.g = g;
        }
        diagram.apply_ratio(&proposal.ratio);
    }
}

#[derive(Clone)]
pub struct RemovePhonon {
    model: Arc<dyn Model>,
    proposal: Option<RemoveProposal>,
    phase_change: Complex64,
    new_g: Vec<Complex64>,
}

#[derive(Clone, Copy)]
struct RemoveProposal {
    left: usize,
    right: usize,
    ratio: weight::LocalRatio,
}

impl RemovePhonon {
    pub fn new(model: Arc<dyn Model>) -> Self {
        Self {
            model,
            proposal: None,
            phase_change: Complex64::new(1.0, 0.0),
            new_g: Vec::new(),
        }
    }

    pub fn phase_change(&self) -> Complex64 {
        self.phase_change
    }
}

impl Update<Diagram> for RemovePhonon {
    fn attempt<R: Rng + ?Sized>(&mut self, diagram: &mut Diagram, rng: &mut R) -> f64 {
        self.proposal = None;
        if diagram.order <= diagram.min_order {
            return -1.0;
        }
        let (left, right) = diagram
            .nth_arc(rng.random_range(0..diagram.arc_count()))
            .expect("selected arc must exist");
        let vertex = diagram.v(left);
        let q_pdf = self.model.propose_phonon_pdf(vertex.q, vertex.branch);
        if !q_pdf.is_finite() || q_pdf <= 0.0 {
            return -1.0;
        }
        let lambda = decay_rate(
            self.model.as_ref(),
            diagram.incoming_momentum(left),
            vertex.q,
            vertex.branch,
        );
        let tau_pdf = time_proposal_pdf(diagram.tau(), vertex.tau, diagram.v(right).tau, lambda);

        // Delayed acceptance, the inverse of the stage in `AddPhonon`.
        let mut first = 1.0;
        if let Some(estimate) = self.model.arc_weight_estimate(vertex.q, vertex.branch) {
            debug_assert!(estimate > 0.0 && estimate.is_finite());
            let log = weight::remove_arc_propagators(diagram, self.model.as_ref(), left, right);
            first = log.exp() / estimate * (diagram.order as f64 * q_pdf * tau_pdf);
            if rng.random::<f64>() >= first {
                return 0.0;
            }
        }

        let ratio =
            weight::remove_arc_ratio(diagram, self.model.as_ref(), left, right, &mut self.new_g);
        self.phase_change = ratio.phase;
        self.proposal = Some(RemoveProposal { left, right, ratio });
        ratio.modulus() * diagram.order as f64 * q_pdf * tau_pdf / first
    }

    fn accept(&mut self, diagram: &mut Diagram) {
        let proposal = self.proposal.take().expect("accepted move has a proposal");
        diagram.remove_arc(proposal.left, proposal.right);
        // new_g covers the old left..=right; the vertices between them moved
        // down by one.
        let inner = diagram.vertices[proposal.left..proposal.right - 1].iter_mut();
        for (vertex, &g) in inner.zip(&self.new_g[1..]) {
            vertex.g = g;
        }
        diagram.apply_ratio(&proposal.ratio);
    }
}

#[derive(Clone)]
pub struct ChangeTau {
    model: Arc<dyn Model>,
    proposal: Option<(f64, weight::LocalRatio)>,
    phase_change: Complex64,
}

impl ChangeTau {
    pub fn new(model: Arc<dyn Model>) -> Self {
        Self {
            model,
            proposal: None,
            phase_change: Complex64::new(1.0, 0.0),
        }
    }
}

impl Update<Diagram> for ChangeTau {
    fn attempt<R: Rng + ?Sized>(&mut self, diagram: &mut Diagram, rng: &mut R) -> f64 {
        self.proposal = None;
        let lower = diagram.v(diagram.tail).prev;
        let lower_tau = if lower == diagram.head { 0.0 } else { diagram.v(lower).tau };
        if lower_tau >= diagram.max_tau {
            return -1.0;
        }
        let tau = lower_tau + rng.random::<f64>() * (diagram.max_tau - lower_tau);
        if tau - lower_tau < DELTA_TAU_LIMIT {
            return -1.0;
        }
        let ratio = weight::shift_tail_ratio(diagram, self.model.as_ref(), tau);
        self.phase_change = ratio.phase;
        self.proposal = Some((tau, ratio));
        ratio.modulus()
    }

    fn accept(&mut self, diagram: &mut Diagram) {
        let (tau, ratio) = self.proposal.take().expect("accepted move has a proposal");
        diagram.set_vertex_tau(diagram.tail, tau);
        diagram.apply_ratio(&ratio);
    }
}

#[derive(Clone)]
pub struct ChangeInternalTau {
    model: Arc<dyn Model>,
    proposal: Option<(usize, f64, weight::LocalRatio)>,
    phase_change: Complex64,
}

impl ChangeInternalTau {
    pub fn new(model: Arc<dyn Model>) -> Self {
        Self {
            model,
            proposal: None,
            phase_change: Complex64::new(1.0, 0.0),
        }
    }
}

impl Update<Diagram> for ChangeInternalTau {
    fn attempt<R: Rng + ?Sized>(&mut self, diagram: &mut Diagram, rng: &mut R) -> f64 {
        self.proposal = None;
        if diagram.order == 0 {
            return -1.0;
        }
        let key = rng.random_range(1..diagram.tail);
        let lower = diagram.v(key - 1).tau;
        let upper = diagram.v(key + 1).tau;
        let tau = lower + rng.random::<f64>() * (upper - lower);
        if tau - lower < DELTA_TAU_LIMIT || upper - tau < DELTA_TAU_LIMIT {
            return -1.0;
        }
        let ratio = weight::shift_vertex_tau_ratio(diagram, self.model.as_ref(), key, tau);
        self.phase_change = ratio.phase;
        self.proposal = Some((key, tau, ratio));
        ratio.modulus()
    }

    fn accept(&mut self, diagram: &mut Diagram) {
        let (key, tau, ratio) = self.proposal.take().expect("accepted move has a proposal");
        diagram.set_vertex_tau(key, tau);
        diagram.apply_ratio(&ratio);
    }
}

fn decay_rate(model: &dyn Model, p: Vector3<f64>, q: Vector3<f64>, branch: usize) -> f64 {
    (model.phonon_energy(q, branch) + model.electron_energy(p - q) - model.electron_energy(p))
        .max(1.0e-6)
}

/// Joint density of (τ1 uniform on (0, τ_ext), τ2 truncated-exponential on
/// (τ1, τ_ext)); the exponential part is rmc-core's shared sampler so the draw
/// in `AddPhonon` and this reverse-move density can never drift apart. Public
/// so downstream flat/GPU engines can replay the identical density.
pub fn time_proposal_pdf(tau_ext: f64, tau1: f64, tau2: f64, lambda: f64) -> f64 {
    exponential_pdf_bounded(tau2, lambda, tau1, tau_ext) / tau_ext
}

struct RngAdapter<'a, R: ?Sized>(&'a mut R);

impl<R: Rng + ?Sized> TryRng for RngAdapter<'_, R> {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> std::result::Result<u32, Infallible> {
        Ok(self.0.next_u32())
    }

    fn try_next_u64(&mut self) -> std::result::Result<u64, Infallible> {
        Ok(self.0.next_u64())
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> std::result::Result<(), Infallible> {
        self.0.fill_bytes(dest);
        Ok(())
    }
}

dispatch_update! {
    #[derive(Clone)]
    pub enum DiagUpdate<Diagram> {
        ChangeTau(ChangeTau),
        ChangeInternalTau(ChangeInternalTau),
        AddPhonon(AddPhonon),
        RemovePhonon(RemovePhonon),
    }
}

pub fn update_set(model: Arc<dyn Model>) -> Result<WeightedUpdateSet<DiagUpdate>> {
    WeightedUpdateSet::new(vec![
        WeightedUpdate::new(DiagUpdate::ChangeTau(ChangeTau::new(model.clone())), 1.0),
        WeightedUpdate::new(
            DiagUpdate::ChangeInternalTau(ChangeInternalTau::new(model.clone())),
            1.0,
        ),
        WeightedUpdate::new(DiagUpdate::AddPhonon(AddPhonon::new(model.clone())), 1.0),
        WeightedUpdate::new(DiagUpdate::RemovePhonon(RemovePhonon::new(model)), 1.0),
    ])
}

pub fn update_set_fixed_tau(model: Arc<dyn Model>) -> Result<WeightedUpdateSet<DiagUpdate>> {
    WeightedUpdateSet::new(vec![
        WeightedUpdate::new(
            DiagUpdate::ChangeInternalTau(ChangeInternalTau::new(model.clone())),
            1.0,
        ),
        WeightedUpdate::new(DiagUpdate::AddPhonon(AddPhonon::new(model.clone())), 1.0),
        WeightedUpdate::new(DiagUpdate::RemovePhonon(RemovePhonon::new(model)), 1.0),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FrohlichModel;
    use crate::weight::weight_modulus;
    use nalgebra::Vector3;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn add_then_remove_is_detailed_balance_inverse() {
        let model: Arc<dyn Model> = Arc::new(FrohlichModel::new(1.0));
        let original = Diagram::new(-1.2, Vector3::zeros(), 10.0, 0, 10);
        let mut diagram = original.clone();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut add = AddPhonon::new(model.clone());
        let add_probability = add.attempt(&mut diagram, &mut rng);
        assert!(add_probability.is_finite() && add_probability > 0.0);
        add.accept(&mut diagram);

        let mut remove = RemovePhonon::new(model.clone());
        let remove_probability = remove.attempt(&mut diagram, &mut rng);
        assert!(remove_probability.is_finite() && remove_probability > 0.0);
        remove.accept(&mut diagram);

        assert!((add_probability * remove_probability - 1.0).abs() < 1.0e-10);
        assert!(
            (weight_modulus(&diagram, model.as_ref()) - weight_modulus(&original, model.as_ref()))
                .abs()
                < 1.0e-10
        );
        assert_eq!(diagram.vertices, original.vertices);
        assert_eq!(diagram.order, original.order);
    }

    /// Fröhlich with an arbitrary (wrong) `arc_weight_estimate`.
    struct Estimated(FrohlichModel);

    impl Model for Estimated {
        fn n_branches(&self) -> usize {
            self.0.n_branches()
        }
        fn electron_energy(&self, k: Vector3<f64>) -> f64 {
            self.0.electron_energy(k)
        }
        fn phonon_energy(&self, q: Vector3<f64>, nu: usize) -> f64 {
            self.0.phonon_energy(q, nu)
        }
        fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, nu: usize) -> Complex64 {
            self.0.vertex(k, q, nu)
        }
        fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
            self.0.propose_phonon(rng)
        }
        fn propose_phonon_pdf(&self, q: Vector3<f64>, nu: usize) -> f64 {
            self.0.propose_phonon_pdf(q, nu)
        }
        fn arc_weight_estimate(&self, q: Vector3<f64>, _nu: usize) -> Option<f64> {
            Some(0.3 + q.norm_squared())
        }
    }

    /// With an estimate, `attempt` returns (true ratio) / (first-stage ratio)
    /// for a move that passed the first stage. Add × remove of the same arc
    /// is then 1 only if the two first-stage ratios are inverse as well,
    /// which is what delayed acceptance needs for detailed balance.
    #[test]
    fn delayed_acceptance_stages_are_inverse() {
        let model: Arc<dyn Model> = Arc::new(Estimated(FrohlichModel::new(1.0)));
        let mut diagram = Diagram::new(-1.2, Vector3::zeros(), 10.0, 0, 10);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut add = AddPhonon::new(model.clone());
        let mut remove = RemovePhonon::new(model);
        let mut checked = 0;
        while checked < 50 {
            let add_probability = add.attempt(&mut diagram, &mut rng);
            let Some(added) = add.proposal else { continue };
            if !(add_probability > 0.0 && add_probability.is_finite()) {
                continue;
            }
            add.accept(&mut diagram);
            // Propose removals until one picks the new arc and passes stage 1.
            for _ in 0..10_000 {
                let remove_probability = remove.attempt(&mut diagram, &mut rng);
                let Some(removed) = remove.proposal else {
                    continue;
                };
                if diagram.v(removed.left).tau != added.tau1
                    || diagram.v(removed.right).tau != added.tau2
                {
                    continue;
                }
                assert!(
                    (add_probability * remove_probability - 1.0).abs() < 1.0e-9,
                    "{add_probability} * {remove_probability} != 1 at order {}",
                    diagram.order
                );
                checked += 1;
                // Keep some arcs so later moves cover existing vertices.
                if diagram.order > 6 {
                    remove.accept(&mut diagram);
                }
                break;
            }
            while diagram.order > 8 {
                if remove.attempt(&mut diagram, &mut rng) >= 0.0 && remove.proposal.is_some() {
                    remove.accept(&mut diagram);
                }
            }
        }
    }
}

use rmc_diagmc::DiagConfig;

#[test]
fn unknown_config_key_is_rejected() {
    let mut value = serde_json::to_value(DiagConfig::default()).unwrap();
    assert!(serde_json::from_value::<DiagConfig>(value.clone()).is_ok());
    // A typo of the optional `chains` key must not fall back to the default.
    value["chanis"] = 8.into();
    let error = serde_json::from_value::<DiagConfig>(value).unwrap_err().to_string();
    assert!(error.contains("chanis"), "{error}");
}

#[test]
fn validate_names_the_offending_field() {
    assert!(DiagConfig::default().validate().is_ok());
    let error = DiagConfig { n_batches: 1, ..DiagConfig::default() }.validate().unwrap_err();
    assert!(error.to_string().contains("n_batches"), "{error}");
}

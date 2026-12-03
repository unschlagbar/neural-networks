use super::*;

#[test]
fn finds_a_nested_field() {
    let body = r#"{"id":"x","choices":[{"index":0,"message":{"role":"assistant",
            "content":"turn on the {lamp}\nline two"}}],"usage":{"total_tokens":9}}"#;
    assert_eq!(
        field(body, "content").unwrap(),
        "turn on the {lamp}\nline two"
    );
    assert_eq!(field(body, "role").unwrap(), "assistant");
    assert_eq!(field(body, "missing"), None);
}

#[test]
fn a_key_name_inside_a_value_does_not_match() {
    let body = r#"{"content":"the word content: is in here","role":"user"}"#;
    assert_eq!(
        field(body, "content").unwrap(),
        "the word content: is in here"
    );
    assert_eq!(field(body, "role").unwrap(), "user");
}

#[test]
fn escape_round_trips() {
    let s = "he said \"hi\"\n\tand \\ left";
    assert_eq!(decode(&format!("{}\"", escape(s))).unwrap(), s);
}

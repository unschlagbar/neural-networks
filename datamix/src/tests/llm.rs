use super::*;

#[test]
fn splits_endpoints() {
    assert_eq!(
        split_endpoint("http://localhost:1234/v1").unwrap(),
        ("localhost".into(), 1234, "/v1".into())
    );
    assert_eq!(
        split_endpoint("127.0.0.1:8080").unwrap(),
        ("127.0.0.1".into(), 8080, "".into())
    );
    assert!(split_endpoint("https://api.example.com/v1").is_err());
}

#[test]
fn dechunks_a_body() {
    assert_eq!(dechunk("4\r\n{\"a\"\r\n3\r\n:1}\r\n0\r\n\r\n"), "{\"a\":1}");
}

#[test]
fn strips_reasoning() {
    assert_eq!(strip_think("<think>hmm</think>\nanswer").trim(), "answer");
    assert_eq!(strip_think("answer"), "answer");
}

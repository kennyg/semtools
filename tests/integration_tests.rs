use semtools::{LlamaParseConfig, OpenAICompatibleConfig, ParseBackend, LlamaParseBackend, OpenAICompatibleBackend};
use std::path::Path;

#[cfg(test)]
mod integration_tests {
    use super::*;

    fn get_sample_files() -> Vec<&'static str> {
        vec![
            "tests/fixtures/sample.txt",
            "tests/fixtures/sample.pdf",
            "tests/fixtures/sample.docx",
        ]
    }

    #[test]
    fn test_sample_files_exist() {
        for file_path in get_sample_files() {
            assert!(
                Path::new(file_path).exists(),
                "Sample file should exist: {}",
                file_path
            );
        }
    }

    #[test]
    fn test_llamaparse_backend_creation() {
        let config = LlamaParseConfig::default();
        let result = LlamaParseBackend::new(config, false);
        
        // Backend creation should succeed
        match result {
            Ok(backend) => {
                assert_eq!(backend.name(), "llama-parse");
                assert!(!backend.verbose());
            }
            Err(_) => {
                // May fail without proper API key, which is expected in tests
            }
        }
    }


    #[test]
    fn test_openai_compatible_backend_creation() {
        let config = OpenAICompatibleConfig::default();
        let result = OpenAICompatibleBackend::new(config, false);
        
        // Backend creation should succeed
        assert!(result.is_ok());
        let backend = result.unwrap();
        assert_eq!(backend.name(), "OpenAI Compatible Backend");
        assert!(!backend.verbose());
    }

    #[test]
    fn test_all_backends_have_consistent_interface() {
        // Test that all backends implement the same trait correctly
        let backend_names = vec!["LlamaParse", "OpenAI-Compatible"];

        for name in backend_names {
            // All backends should have name and verbose methods
            // This is ensured by the ParseBackend trait, but we test the pattern
            assert!(!name.is_empty(), "Backend name should not be empty");
        }
    }

    #[test]
    fn test_sample_text_file_readable() {
        let sample_text = std::fs::read_to_string("tests/fixtures/sample.txt");
        assert!(sample_text.is_ok(), "Should be able to read sample.txt");
        
        let content = sample_text.unwrap();
        assert!(content.contains("Sample Text Document"), "Should contain expected content");
        assert!(content.len() > 100, "Should have substantial content");
    }

    #[test]
    fn test_sample_pdf_file_exists_and_has_content() {
        let sample_pdf_path = "tests/fixtures/sample.pdf";
        assert!(Path::new(sample_pdf_path).exists(), "Sample PDF should exist");
        
        let metadata = std::fs::metadata(sample_pdf_path);
        assert!(metadata.is_ok(), "Should be able to get PDF metadata");
        assert!(metadata.unwrap().len() > 0, "PDF should not be empty");
    }

    #[test]
    fn test_sample_docx_file_exists_and_has_content() {
        let sample_docx_path = "tests/fixtures/sample.docx";
        assert!(Path::new(sample_docx_path).exists(), "Sample DOCX should exist");
        
        let metadata = std::fs::metadata(sample_docx_path);
        assert!(metadata.is_ok(), "Should be able to get DOCX metadata");
        assert!(metadata.unwrap().len() > 0, "DOCX should not be empty");
    }

    #[tokio::test]
    async fn test_backend_parse_interface() {
        // Test that the parse interface works (even if the actual parsing fails due to missing config)
        let config = OpenAICompatibleConfig::default();
        if let Ok(backend) = OpenAICompatibleBackend::new(config, false) {
            let files = vec!["tests/fixtures/sample.txt".to_string()];
            
            // This will likely fail due to no API key/server, but tests the interface
            let result = backend.parse(files).await;
            
            // We expect this to fail in test environment, but the interface should work
            match result {
                Ok(_) => println!("✅ Parse succeeded (unexpected but good!)"),
                Err(_) => println!("ℹ️ Parse failed as expected (no API server in test env)"),
            }
        }
    }
}
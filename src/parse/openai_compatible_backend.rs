use crate::parse::{backend_trait::ParseBackend, cache::CacheManager};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{fs, time::Duration};
use tokio::{task::JoinHandle, time::sleep};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAICompatibleConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub max_retries: usize,
    pub retry_delay_ms: u64,
    pub num_ongoing_requests: usize,
}

impl Default for OpenAICompatibleConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: None,
            model: "gpt-4".to_string(),
            temperature: 0.3,
            max_tokens: 4096,
            chunk_size: 3000,
            chunk_overlap: 200,
            max_retries: 3,
            retry_delay_ms: 1000,
            num_ongoing_requests: 5,
        }
    }
}

impl OpenAICompatibleConfig {
    pub fn from_config_file(path: &str) -> Result<Self> {
        // Try to read the specified config file
        if std::path::Path::new(path).exists() {
            let contents = fs::read_to_string(path)?;
            let config: OpenAICompatibleConfig = serde_json::from_str(&contents)
                .map_err(|e| anyhow!("Invalid JSON in config file {}: {}", path, e))?;
            return Ok(config);
        }

        // Check for environment variables as fallback
        let mut config = Self::default();

        // Allow base_url override via environment
        if let Ok(base_url) = std::env::var("OPENAI_BASE_URL") {
            config.base_url = base_url;
        }

        // Allow API key override via environment
        if let Ok(api_key) = std::env::var("OPENAI_API_KEY") {
            config.api_key = Some(api_key);
        }

        // Allow model override via environment
        if let Ok(model) = std::env::var("OPENAI_MODEL") {
            config.model = model;
        }

        Ok(config)
    }

    /// Get the expected config file path
    pub fn default_config_path() -> Option<String> {
        dirs::home_dir().map(|home| {
            home.join(".openai_compatible_parse_config.json")
                .to_string_lossy()
                .to_string()
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f32,
    max_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Choice {
    message: ChatMessage,
}

pub struct OpenAICompatibleBackend {
    config: OpenAICompatibleConfig,
    cache_manager: CacheManager,
    verbose: bool,
    client: reqwest::Client,
}

impl OpenAICompatibleBackend {
    pub fn new(config: OpenAICompatibleConfig, verbose: bool) -> Result<Self> {
        let cache_dir = dirs::home_dir()
            .ok_or_else(|| anyhow!("Could not find home directory"))?
            .join(".parse")
            .join("openai_compatible");

        fs::create_dir_all(&cache_dir)?;

        Ok(Self {
            config,
            cache_manager: CacheManager::new(cache_dir),
            verbose,
            client: reqwest::Client::new(),
        })
    }

    async fn parse_document(&self, file_path: &str) -> Result<String> {
        // Read the file content
        let content = fs::read_to_string(file_path)?;

        // Split into chunks if necessary
        let chunks = self.split_into_chunks(&content);
        let mut parsed_content = String::new();

        for (i, chunk) in chunks.iter().enumerate() {
            if self.verbose {
                eprintln!("   Processing chunk {} of {}", i + 1, chunks.len());
            }

            let chunk_result = self.process_chunk(chunk).await?;
            parsed_content.push_str(&chunk_result);
            if i < chunks.len() - 1 {
                parsed_content.push('\n');
            }
        }

        Ok(parsed_content)
    }

    async fn process_chunk(&self, chunk: &str) -> Result<String> {
        let mut retry_count = 0;
        
        loop {
            match self.send_chat_request(chunk).await {
                Ok(response) => return Ok(response),
                Err(e) => {
                    retry_count += 1;
                    if retry_count > self.config.max_retries {
                        return Err(anyhow!("Max retries exceeded: {}", e));
                    }
                    
                    if self.verbose {
                        eprintln!("   Retry {} after error: {}", retry_count, e);
                    }
                    
                    sleep(Duration::from_millis(self.config.retry_delay_ms)).await;
                }
            }
        }
    }

    async fn send_chat_request(&self, content: &str) -> Result<String> {
        let prompt = format!(
            "Please extract and parse the following document content into clean, structured markdown. \
            Preserve the original structure, headings, and formatting as much as possible:\n\n{}",
            content
        );

        let request = ChatRequest {
            model: self.config.model.clone(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: prompt,
            }],
            temperature: self.config.temperature,
            max_tokens: self.config.max_tokens,
        };

        let mut req_builder = self
            .client
            .post(&format!("{}/chat/completions", self.config.base_url))
            .json(&request)
            .header("Content-Type", "application/json");

        // Add authorization header if API key is provided
        if let Some(api_key) = &self.config.api_key {
            req_builder = req_builder.header("Authorization", format!("Bearer {}", api_key));
        }

        let response = req_builder.send().await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_default();
            return Err(anyhow!("API request failed with status {}: {}", status, error_text));
        }

        let chat_response: ChatResponse = response.json().await?;
        
        if chat_response.choices.is_empty() {
            return Err(anyhow!("No choices in response"));
        }

        Ok(chat_response.choices[0].message.content.clone())
    }

    fn split_into_chunks(&self, content: &str) -> Vec<String> {
        if content.len() <= self.config.chunk_size {
            return vec![content.to_string()];
        }

        let mut chunks = Vec::new();
        let mut start = 0;

        while start < content.len() {
            let end = std::cmp::min(start + self.config.chunk_size, content.len());
            let chunk = &content[start..end];
            chunks.push(chunk.to_string());

            if end >= content.len() {
                break;
            }

            start = end - self.config.chunk_overlap;
        }

        chunks
    }
}

#[async_trait]
impl ParseBackend for OpenAICompatibleBackend {
    fn name(&self) -> &str {
        "OpenAI Compatible Backend"
    }

    fn verbose(&self) -> bool {
        self.verbose
    }

    async fn parse(&self, file_paths: Vec<String>) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
        if self.verbose {
            eprintln!("🚀 Starting OpenAI-compatible parsing for {} files", file_paths.len());
        }

        // Check cache first
        let mut results = Vec::new();
        let mut tasks: Vec<JoinHandle<Result<String, Box<dyn std::error::Error + Send + Sync>>>> = Vec::new();
        let mut cached_files = Vec::new();

        for file_path in &file_paths {
            match self.cache_manager.get_cached_result(file_path).await {
                Ok(cached_path) => {
                    if self.verbose {
                        eprintln!("✅ Using cached result for: {}", file_path);
                    }
                    results.push(cached_path);
                    cached_files.push(file_path.clone());
                }
                Err(_) => {
                    // No cached result, will process later
                }
            }
        }

        // Process non-cached files
        let files_to_process: Vec<_> = file_paths
            .into_iter()
            .filter(|path| !cached_files.contains(path))
            .collect();

        if !files_to_process.is_empty() {
            let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(self.config.num_ongoing_requests));

            for file_path in files_to_process {
                let client = self.client.clone();
                let config = self.config.clone();
                let verbose = self.verbose;
                let permit = semaphore.clone();

                let task = tokio::spawn(async move {
                    let _permit = permit.acquire().await
                        .map_err(|e| Box::new(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())) as Box<dyn std::error::Error + Send + Sync>)?;

                    if verbose {
                        eprintln!("📄 Processing: {}", file_path);
                    }

                    // Create cache manager for this task
                    let cache_dir = dirs::home_dir()
                        .ok_or_else(|| Box::new(std::io::Error::new(std::io::ErrorKind::Other, "Could not find home directory")) as Box<dyn std::error::Error + Send + Sync>)?
                        .join(".parse")
                        .join("openai_compatible");
                    
                    let cache_manager = CacheManager::new(cache_dir);

                    // Create a temporary backend instance for this task
                    let temp_backend = OpenAICompatibleBackend {
                        config,
                        cache_manager,
                        verbose,
                        client,
                    };

                    let parsed_content = temp_backend.parse_document(&file_path).await
                        .map_err(|e| Box::new(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())) as Box<dyn std::error::Error + Send + Sync>)?;

                    // Save to cache and return the cached file path  
                    let file_path_ref = file_path.clone();
                    temp_backend.cache_manager.write_results_to_disk(&file_path, &parsed_content).await
                        .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

                    temp_backend.cache_manager.get_cached_result(&file_path_ref).await
                        .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)
                });

                tasks.push(task);
            }

            // Wait for all tasks to complete
            for task in tasks {
                match task.await {
                    Ok(Ok(result_path)) => {
                        results.push(result_path);
                    }
                    Ok(Err(e)) => return Err(e),
                    Err(e) => return Err(Box::new(std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))),
                }
            }
        }

        if self.verbose {
            eprintln!("🎉 Completed parsing {} files", results.len());
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use std::io::Write;

    #[test]
    fn test_openai_config_default() {
        let config = OpenAICompatibleConfig::default();
        assert_eq!(config.base_url, "https://api.openai.com/v1");
        assert_eq!(config.model, "gpt-4");
        assert_eq!(config.temperature, 0.3);
        assert_eq!(config.max_tokens, 4096);
        assert_eq!(config.chunk_size, 3000);
    }

    #[test]
    fn test_openai_config_from_file() -> anyhow::Result<()> {
        let dir = tempdir()?;
        let file_path = dir.path().join("config.json");
        let mut tmp_file = std::fs::File::create(&file_path)?;
        writeln!(
            tmp_file,
            r#"{{
                "base_url": "http://localhost:1234/v1",
                "model": "gpt-4", 
                "temperature": 0.7,
                "max_tokens": 2048,
                "chunk_size": 3000,
                "chunk_overlap": 200,
                "max_retries": 3,
                "retry_delay_ms": 1000,
                "num_ongoing_requests": 5
            }}"#
        )?;

        let config = OpenAICompatibleConfig::from_config_file(&file_path.to_string_lossy())?;
        assert_eq!(config.base_url, "http://localhost:1234/v1");
        assert_eq!(config.model, "gpt-4");
        assert_eq!(config.temperature, 0.7);
        assert_eq!(config.max_tokens, 2048);
        Ok(())
    }

    #[test]
    fn test_openai_config_from_nonexistent_file() -> anyhow::Result<()> {
        let config = OpenAICompatibleConfig::from_config_file("/nonexistent/path.json")?;
        // Should return default config
        assert_eq!(config.base_url, "https://api.openai.com/v1");
        Ok(())
    }

    #[test]
    fn test_openai_backend_creation() -> anyhow::Result<()> {
        let config = OpenAICompatibleConfig::default();
        let backend = OpenAICompatibleBackend::new(config, false)?;
        assert_eq!(backend.name(), "OpenAI Compatible Backend");
        assert!(!backend.verbose());
        Ok(())
    }

    #[test]
    fn test_chunk_splitting() -> anyhow::Result<()> {
        let config = OpenAICompatibleConfig {
            chunk_size: 20,
            chunk_overlap: 5,
            ..Default::default()
        };
        let backend = OpenAICompatibleBackend::new(config, false)?;

        let content = "This is a long piece of content that should be split into chunks";
        let chunks = backend.split_into_chunks(content);

        assert!(chunks.len() > 1, "Content should be split into multiple chunks");
        assert!(chunks[0].len() <= 20, "First chunk should respect size limit");
        Ok(())
    }

    #[test]
    fn test_small_content_no_splitting() -> anyhow::Result<()> {
        let config = OpenAICompatibleConfig::default();
        let backend = OpenAICompatibleBackend::new(config, false)?;

        let content = "Short content";
        let chunks = backend.split_into_chunks(content);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], content);
        Ok(())
    }
}
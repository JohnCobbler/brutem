use nix::sys::signal::{self, Signal};
use nix::unistd::Pid;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};

/// Configuration for the brutem server process.
#[derive(Clone, Debug)]
pub struct Config {
    /// Path to the brutem binary.
    pub binary_path: String,
    /// Port to bind brutem on.
    pub port: u16,
    /// Ollama URL for brutem to connect to.
    pub ollama_url: String,
    /// Working directory for the brutem process (where bruterm.db will live).
    pub work_dir: String,
}

impl Config {
    /// The WebSocket URL for connecting to brutem.
    pub fn ws_url(&self) -> String {
        format!("ws://127.0.0.1:{}/ws", self.port)
    }

    /// The HTTP URL for health checking.
    pub fn http_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// The database path within the working directory.
    pub fn db_path(&self) -> String {
        format!("{}/bruterm.db", self.work_dir)
    }

    /// The bind address.
    pub fn bind_addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }
}

/// Start a fresh brutem server process.
/// Returns the Child handle for the spawned process.
pub async fn start_brutem(config: &Config) -> std::io::Result<Child> {
    // Ensure work directory exists
    std::fs::create_dir_all(&config.work_dir)?;

    let child = Command::new(&config.binary_path)
        .current_dir(&config.work_dir)
        .env("BRUTEM_BIND", config.bind_addr())
        .env("BRUTEM_OLLAMA_URL", &config.ollama_url)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;

    Ok(child)
}

/// Kill a running brutem process.
pub fn kill_brutem(child: &Child) -> Result<(), String> {
    if let Some(pid) = child.id() {
        signal::kill(Pid::from_raw(pid as i32), Signal::SIGKILL)
            .map_err(|e| format!("Failed to kill brutem (pid {}): {}", pid, e))
    } else {
        Err("Process has no PID (already exited?)".to_string())
    }
}

/// Send SIGTERM to a running brutem process (graceful shutdown).
pub fn term_brutem(child: &Child) -> Result<(), String> {
    if let Some(pid) = child.id() {
        signal::kill(Pid::from_raw(pid as i32), Signal::SIGTERM)
            .map_err(|e| format!("Failed to SIGTERM brutem (pid {}): {}", pid, e))
    } else {
        Err("Process has no PID (already exited?)".to_string())
    }
}

/// Wait for brutem to become ready by polling the HTTP endpoint.
pub async fn wait_for_ready(config: &Config, timeout_duration: Duration) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + timeout_duration;

    loop {
        if tokio::time::Instant::now() >= deadline {
            return Err(format!(
                "Brutem did not become ready within {:?}",
                timeout_duration
            ));
        }

        // Try to connect via TCP
        match tokio::time::timeout(
            Duration::from_millis(500),
            tokio::net::TcpStream::connect(config.bind_addr()),
        )
        .await
        {
            Ok(Ok(_)) => return Ok(()),
            _ => {
                sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

/// Full reset protocol:
/// 1. Kill any existing process
/// 2. Delete the database
/// 3. Start a fresh instance
/// 4. Wait for it to be ready
pub async fn reset_brutem(
    config: &Config,
    existing_child: Option<&mut Child>,
) -> Result<Child, String> {
    // Step 1: Kill existing process if any
    if let Some(child) = existing_child {
        if let Some(pid) = child.id() {
            eprintln!("[edd] Killing existing brutem process (pid {})", pid);
            let _ = kill_brutem(child);
            // Wait briefly for it to die
            let _ = timeout(Duration::from_secs(2), child.wait()).await;
        }
    }

    // Step 2: Delete the database file
    let db_path = config.db_path();
    if Path::new(&db_path).exists() {
        std::fs::remove_file(&db_path)
            .map_err(|e| format!("Failed to delete DB at {}: {}", db_path, e))?;
        eprintln!("[edd] Deleted database: {}", db_path);
    }
    // Also remove WAL and SHM files
    let wal_path = format!("{}-wal", db_path);
    let shm_path = format!("{}-shm", db_path);
    let _ = std::fs::remove_file(&wal_path);
    let _ = std::fs::remove_file(&shm_path);

    // Step 3: Start fresh instance
    eprintln!("[edd] Starting brutem on port {}", config.port);
    let child = start_brutem(config)
        .await
        .map_err(|e| format!("Failed to start brutem: {}", e))?;

    // Step 4: Wait for readiness
    wait_for_ready(config, Duration::from_secs(10)).await?;
    eprintln!("[edd] Brutem is ready");

    Ok(child)
}

/// Clean up after a test session: remove temp files created by FillDisk, etc.
pub fn cleanup_work_dir(config: &Config) {
    let fill_path = format!("{}/edd_fill_disk.tmp", config.work_dir);
    let _ = std::fs::remove_file(&fill_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_urls() {
        let config = Config {
            binary_path: "/usr/bin/brutem".into(),
            port: 9090,
            ollama_url: "http://localhost:11434".into(),
            work_dir: "/tmp/edd_test".into(),
        };

        assert_eq!(config.ws_url(), "ws://127.0.0.1:9090/ws");
        assert_eq!(config.http_url(), "http://127.0.0.1:9090");
        assert_eq!(config.db_path(), "/tmp/edd_test/bruterm.db");
        assert_eq!(config.bind_addr(), "127.0.0.1:9090");
    }
}

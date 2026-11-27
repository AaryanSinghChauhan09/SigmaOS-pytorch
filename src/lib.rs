#![forbid(unsafe_code)]
//! SigmaOS PyTorch integration: model registry and training lifecycle management.

use thiserror::Error;
use serde::{Deserialize, Serialize};

#[derive(Debug, Error)]
pub enum PyTorchError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("invalid hyperparameter: {0}")]
    InvalidHyperparameter(String),
    #[error("training not started: {0}")]
    TrainingNotStarted(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ModelState {
    Defined,
    Training,
    Trained,
    Exported,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hyperparameters {
    pub learning_rate: f64,
    pub batch_size: u32,
    pub epochs: u32,
    pub optimizer: String,
}

impl Hyperparameters {
    pub fn new(learning_rate: f64, batch_size: u32, epochs: u32, optimizer: &str) -> Result<Self, PyTorchError> {
        if learning_rate <= 0.0 || learning_rate >= 1.0 {
            return Err(PyTorchError::InvalidHyperparameter(format!("learning_rate {} must be in (0, 1)", learning_rate)));
        }
        if batch_size == 0 { return Err(PyTorchError::InvalidHyperparameter("batch_size must be > 0".into())); }
        Ok(Self { learning_rate, batch_size, epochs, optimizer: optimizer.to_string() })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PytorchModel {
    pub name: String,
    pub architecture: String,
    pub state: ModelState,
    pub hparams: Option<Hyperparameters>,
    pub metrics: Vec<(String, f64)>,
}

impl PytorchModel {
    pub fn new(name: &str, architecture: &str) -> Self {
        Self { name: name.to_string(), architecture: architecture.to_string(), state: ModelState::Defined, hparams: None, metrics: Vec::new() }
    }
    pub fn set_hyperparameters(&mut self, hp: Hyperparameters) { self.hparams = Some(hp); }
    pub fn start_training(&mut self) { self.state = ModelState::Training; }
    pub fn complete_training(&mut self) { self.state = ModelState::Trained; }
    pub fn export(&mut self) -> Result<(), PyTorchError> {
        if self.state != ModelState::Trained {
            return Err(PyTorchError::TrainingNotStarted(self.name.clone()));
        }
        self.state = ModelState::Exported;
        Ok(())
    }
    pub fn log_metric(&mut self, name: &str, value: f64) { self.metrics.push((name.to_string(), value)); }
}

pub struct PyTorchRegistry {
    models: Vec<PytorchModel>,
}

impl PyTorchRegistry {
    pub fn new() -> Self { Self { models: Vec::new() } }
    pub fn register(&mut self, m: PytorchModel) { self.models.push(m); }
    pub fn get_model(&self, name: &str) -> Result<&PytorchModel, PyTorchError> {
        self.models.iter().find(|m| m.name == name)
            .ok_or_else(|| PyTorchError::ModelNotFound(name.to_string()))
    }
    pub fn trained_models(&self) -> Vec<&PytorchModel> {
        self.models.iter().filter(|m| m.state == ModelState::Trained || m.state == ModelState::Exported).collect()
    }
}

impl Default for PyTorchRegistry { fn default() -> Self { Self::new() } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_model_training_lifecycle_aaa() {
        // Arrange
        let mut registry = PyTorchRegistry::new();
        let mut model = PytorchModel::new("resnet50", "ResNet-50");
        let hp = Hyperparameters::new(0.001, 32, 100, "Adam").unwrap();
        // Act
        model.set_hyperparameters(hp);
        model.start_training();
        model.log_metric("val_accuracy", 0.92);
        model.complete_training();
        registry.register(model);
        // Assert
        assert_eq!(registry.trained_models().len(), 1);
        assert_eq!(registry.trained_models()[0].metrics[0].1, 0.92);
    }
    #[test]
    fn test_export_before_training_aaa() {
        // Arrange
        let mut model = PytorchModel::new("vgg16", "VGG-16");
        // Act
        let result = model.export();
        // Assert
        assert!(matches!(result, Err(PyTorchError::TrainingNotStarted(_))));
    }
    #[test]
    fn test_invalid_learning_rate_aaa() {
        // Arrange / Act
        let result = Hyperparameters::new(1.5, 32, 10, "SGD");
        // Assert
        assert!(matches!(result, Err(PyTorchError::InvalidHyperparameter(_))));
    }
    #[test]
    fn test_model_not_found_aaa() {
        // Arrange
        let registry = PyTorchRegistry::new();
        // Act
        let result = registry.get_model("nonexistent");
        // Assert
        assert!(matches!(result, Err(PyTorchError::ModelNotFound(_))));
    }
}

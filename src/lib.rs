pub mod activation;
pub mod datasets;
pub mod error;
pub mod layer;
pub mod loss;
pub mod matrix;
pub mod network;
pub mod optimizer;
pub mod rng;
pub mod serialize;

pub use activation::Activation;
pub use error::{NnError, Result};
pub use layer::{DenseLayer, DropoutLayer, Layer};
pub use loss::Loss;
pub use matrix::Matrix;
pub use network::{EpochMetrics, Sequential, TrainConfig};
pub use optimizer::{Adam, Optimizer, Sgd};
pub use rng::Rng;

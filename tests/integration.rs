use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use nnrust::datasets;
use nnrust::serialize;
use nnrust::{Activation, Loss, Matrix, NnError, Optimizer, Rng, Sequential, TrainConfig};

#[test]
fn xor_converges_with_adam() {
    let (x, y) = datasets::xor();
    let mut rng = Rng::new(42);
    let mut net = Sequential::new();
    net.add_dense(2, 8, Activation::Tanh, &mut rng).unwrap();
    net.add_dense(8, 1, Activation::Sigmoid, &mut rng).unwrap();

    let mut opt = Optimizer::adam(0.05).unwrap();
    let cfg = TrainConfig {
        epochs: 500,
        batch_size: 4,
        shuffle: false,
        seed: 42,
    };

    let history = net
        .fit(&x, &y, None, Loss::BinaryCrossEntropy, &mut opt, &cfg)
        .unwrap();
    let last = history.last().unwrap();
    assert!(last.train_loss < 0.05, "final loss was {}", last.train_loss);
    assert_eq!(last.train_accuracy, Some(1.0));
}

#[test]
fn xor_converges_with_sgd_momentum() {
    let (x, y) = datasets::xor();
    let mut rng = Rng::new(100);
    let mut net = Sequential::new();
    net.add_dense(2, 10, Activation::Tanh, &mut rng).unwrap();
    net.add_dense(10, 1, Activation::Sigmoid, &mut rng).unwrap();

    let mut opt = Optimizer::sgd(0.25, 0.9, 0.0).unwrap();
    let cfg = TrainConfig {
        epochs: 600,
        batch_size: 4,
        shuffle: false,
        seed: 100,
    };

    let history = net
        .fit(&x, &y, None, Loss::BinaryCrossEntropy, &mut opt, &cfg)
        .unwrap();
    let last = history.last().unwrap();
    assert!(last.train_loss < 0.05, "final loss was {}", last.train_loss);
    assert_eq!(last.train_accuracy, Some(1.0));
}

#[test]
fn spiral_three_class_converges_above_94_percent() {
    let (x, y) = datasets::spiral(100, 3, 1337).unwrap();
    let ((tx, ty), (vx, vy)) = datasets::train_val_split(&x, &y, 0.2, 99).unwrap();

    let mut rng = Rng::new(7);
    let mut net = Sequential::new();
    net.add_dense(2, 48, Activation::ReLU, &mut rng).unwrap();
    net.add_dropout(0.05, 17).unwrap();
    net.add_dense(48, 48, Activation::ReLU, &mut rng).unwrap();
    net.add_dense(48, 3, Activation::Linear, &mut rng).unwrap();

    let mut opt = Optimizer::adamw(0.015, 0.9, 0.999, 1e-8, 1e-4).unwrap();
    let cfg = TrainConfig {
        epochs: 220,
        batch_size: 32,
        shuffle: true,
        seed: 7,
    };

    let history = net
        .fit(
            &tx,
            &ty,
            Some((&vx, &vy)),
            Loss::SoftmaxCrossEntropy,
            &mut opt,
            &cfg,
        )
        .unwrap();

    let last = history.last().unwrap();
    let val_acc = last.val_accuracy.unwrap();
    assert!(
        val_acc >= 0.94,
        "expected val_acc >= 0.94, got {val_acc:.4}"
    );
}

#[test]
fn sine_wave_regression_converges_to_low_mse() {
    let (x, y) = datasets::sine_wave(200, 0.01, 2026).unwrap();
    let ((tx, ty), (vx, vy)) = datasets::train_val_split(&x, &y, 0.2, 55).unwrap();

    let mut rng = Rng::new(314);
    let mut net = Sequential::new();
    net.add_dense(1, 32, Activation::Tanh, &mut rng).unwrap();
    net.add_dense(32, 32, Activation::Tanh, &mut rng).unwrap();
    net.add_dense(32, 1, Activation::Linear, &mut rng).unwrap();

    let mut opt = Optimizer::adam(0.01).unwrap();
    let cfg = TrainConfig {
        epochs: 240,
        batch_size: 20,
        shuffle: true,
        seed: 314,
    };

    let history = net
        .fit(&tx, &ty, Some((&vx, &vy)), Loss::Mse, &mut opt, &cfg)
        .unwrap();
    let val_mse = history.last().unwrap().val_loss.unwrap();
    assert!(val_mse < 0.01, "expected val_mse < 0.01, got {val_mse:.6}");
}

#[test]
fn end_to_end_gradient_check_across_losses_and_activations() {
    let mut rng = Rng::new(501);
    let mut net_bce = Sequential::new();
    net_bce
        .add_dense(3, 5, Activation::LeakyReLU(0.1), &mut rng)
        .unwrap();
    net_bce
        .add_dense(5, 1, Activation::Sigmoid, &mut rng)
        .unwrap();
    let x = Matrix::from_vec(2, 3, vec![0.3, -0.7, 0.5, -0.2, 0.8, -0.4]).unwrap();
    let y_bin = Matrix::from_vec(2, 1, vec![1.0, 0.0]).unwrap();
    let err_bce = net_bce
        .max_gradient_error(&x, &y_bin, Loss::BinaryCrossEntropy, 1e-6)
        .unwrap();
    assert!(err_bce < 1e-6, "bce gradient error was {err_bce}");

    let mut net_sm = Sequential::new();
    net_sm.add_dense(3, 4, Activation::Tanh, &mut rng).unwrap();
    net_sm
        .add_dense(4, 3, Activation::Softmax, &mut rng)
        .unwrap();
    let y_probs = Matrix::from_vec(2, 3, vec![0.7, 0.2, 0.1, 0.1, 0.3, 0.6]).unwrap();
    let err_sm = net_sm
        .max_gradient_error(&x, &y_probs, Loss::Mse, 1e-6)
        .unwrap();
    assert!(err_sm < 1e-6, "softmax+mse gradient error was {err_sm}");
}

#[test]
fn disk_serialization_roundtrip_and_corruption_guards() {
    let mut rng = Rng::new(88);
    let mut net = Sequential::new();
    net.add_dense(2, 6, Activation::ReLU, &mut rng).unwrap();
    net.add_dropout(0.2, 9).unwrap();
    net.add_dense(6, 3, Activation::Linear, &mut rng).unwrap();

    let x = Matrix::from_vec(3, 2, vec![0.2, -0.1, -0.8, 0.5, 1.1, 0.3]).unwrap();
    let expected = net.predict(&x).unwrap();

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = env::temp_dir().join(format!("nnrust_test_{nanos}.nnrs"));

    serialize::save_to_file(&net, &path).unwrap();
    let mut loaded = serialize::load_from_file(&path).unwrap();
    let _ = fs::remove_file(&path);

    let actual = loaded.predict(&x).unwrap();
    assert_eq!(expected, actual);

    assert!(matches!(
        serialize::from_bytes(b"short"),
        Err(NnError::Serialization(_))
    ));
    let mut bad_magic = serialize::to_bytes(&net);
    bad_magic[0] = b'X';
    assert!(matches!(
        serialize::from_bytes(&bad_magic),
        Err(NnError::Serialization(_))
    ));
}

#[test]
fn adversarial_edge_cases_handled_gracefully() {
    let mut rng = Rng::new(13);
    let mut net = Sequential::new();
    net.add_dense(2, 4, Activation::ReLU, &mut rng).unwrap();
    net.add_dense(4, 1, Activation::Linear, &mut rng).unwrap();

    let single_x = Matrix::from_vec(1, 2, vec![0.5, -0.5]).unwrap();
    let single_y = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
    let mut opt = Optimizer::adam(0.01).unwrap();
    let loss = net
        .train_batch(&single_x, &single_y, Loss::Mse, &mut opt)
        .unwrap();
    assert!(loss.is_finite());

    let bad_x = Matrix::ones(2, 5);
    assert!(matches!(
        net.predict(&bad_x),
        Err(NnError::ShapeMismatch { .. })
    ));

    let bad_cfg = TrainConfig {
        epochs: 1,
        batch_size: 0,
        shuffle: false,
        seed: 1,
    };
    assert!(matches!(
        net.fit(&single_x, &single_y, None, Loss::Mse, &mut opt, &bad_cfg),
        Err(NnError::InvalidArgument(_))
    ));

    let two_y = Matrix::ones(2, 1);
    assert!(matches!(
        net.fit(
            &single_x,
            &two_y,
            None,
            Loss::Mse,
            &mut opt,
            &TrainConfig::default()
        ),
        Err(NnError::ShapeMismatch { .. })
    ));
}

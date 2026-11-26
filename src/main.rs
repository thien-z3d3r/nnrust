use std::env;
use std::process;

use nnrust::datasets;
use nnrust::serialize;
use nnrust::{Activation, Loss, Optimizer, Result, Rng, Sequential, TrainConfig};

fn main() {
    let task = env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let outcome = match task.as_str() {
        "xor" => run_xor(),
        "spiral" => run_spiral(),
        "sine" => run_sine(),
        "all" => run_xor()
            .and_then(|_| run_spiral())
            .and_then(|_| run_sine()),
        other => {
            eprintln!("Unknown task '{other}'. Usage: nnrust [all|xor|spiral|sine]");
            process::exit(2);
        }
    };

    if let Err(err) = outcome {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}

fn run_xor() -> Result<()> {
    println!("Demo 1: xor binary classification");
    let (x, y) = datasets::xor();
    let mut rng = Rng::new(42);
    let mut net = Sequential::new();
    net.add_dense(2, 8, Activation::Tanh, &mut rng)?;
    net.add_dense(8, 1, Activation::Sigmoid, &mut rng)?;

    let mut opt = Optimizer::adam(0.05)?;
    let cfg = TrainConfig {
        epochs: 600,
        batch_size: 4,
        shuffle: false,
        seed: 42,
    };

    let history = net.fit(&x, &y, None, Loss::BinaryCrossEntropy, &mut opt, &cfg)?;
    let last = history.last().expect("at least one epoch");
    println!(
        "Params: {} | Final bce loss: {:.6} | Accuracy: {:.1}%",
        net.param_count(),
        last.train_loss,
        last.train_accuracy.unwrap_or(0.0) * 100.0
    );

    let preds = net.predict(&x)?;
    for r in 0..x.rows() {
        println!(
            "  [{:.0}, {:.0}] -> {:.4} (target {:.0})",
            x.get(r, 0),
            x.get(r, 1),
            preds.get(r, 0),
            y.get(r, 0)
        );
    }
    println!();
    Ok(())
}

fn run_spiral() -> Result<()> {
    println!("Demo 2: 3-class non-linear spiral classification");
    let (x, y) = datasets::spiral(120, 3, 1337)?;
    let ((tx, ty), (vx, vy)) = datasets::train_val_split(&x, &y, 0.2, 99)?;

    let mut rng = Rng::new(7);
    let mut net = Sequential::new();
    net.add_dense(2, 48, Activation::ReLU, &mut rng)?;
    net.add_dropout(0.05, 17)?;
    net.add_dense(48, 48, Activation::ReLU, &mut rng)?;
    net.add_dense(48, 3, Activation::Linear, &mut rng)?;

    let mut opt = Optimizer::adamw(0.015, 0.9, 0.999, 1e-8, 1e-4)?;
    let cfg = TrainConfig {
        epochs: 220,
        batch_size: 32,
        shuffle: true,
        seed: 7,
    };

    let history = net.fit(
        &tx,
        &ty,
        Some((&vx, &vy)),
        Loss::SoftmaxCrossEntropy,
        &mut opt,
        &cfg,
    )?;

    for m in history
        .iter()
        .filter(|m| m.epoch == 1 || m.epoch % 55 == 0 || m.epoch == cfg.epochs)
    {
        println!(
            "  epoch {:>3}: train_loss={:.4} train_acc={:.1}% | val_loss={:.4} val_acc={:.1}%",
            m.epoch,
            m.train_loss,
            m.train_accuracy.unwrap_or(0.0) * 100.0,
            m.val_loss.unwrap_or(0.0),
            m.val_accuracy.unwrap_or(0.0) * 100.0
        );
    }

    let bytes = serialize::to_bytes(&net);
    let mut reloaded = serialize::from_bytes(&bytes)?;
    let before = net.predict(&vx)?;
    let after = reloaded.predict(&vx)?;
    let max_diff = before.max_abs_diff(&after)?;
    println!(
        "Serialized model: {} bytes ({} params), reload max_abs_diff={:.2e}",
        bytes.len(),
        net.param_count(),
        max_diff
    );
    println!();
    Ok(())
}

fn run_sine() -> Result<()> {
    println!("Demo 3: sine wave regression");
    let (x, y) = datasets::sine_wave(240, 0.02, 2026)?;
    let ((tx, ty), (vx, vy)) = datasets::train_val_split(&x, &y, 0.2, 55)?;

    let mut rng = Rng::new(314);
    let mut net = Sequential::new();
    net.add_dense(1, 32, Activation::Tanh, &mut rng)?;
    net.add_dense(32, 32, Activation::Tanh, &mut rng)?;
    net.add_dense(32, 1, Activation::Linear, &mut rng)?;

    let mut opt = Optimizer::adam(0.01)?;
    let cfg = TrainConfig {
        epochs: 250,
        batch_size: 24,
        shuffle: true,
        seed: 314,
    };

    let history = net.fit(&tx, &ty, Some((&vx, &vy)), Loss::Mse, &mut opt, &cfg)?;
    let last = history.last().expect("at least one epoch");
    println!(
        "Params: {} | Train mse: {:.6} | Val mse: {:.6}",
        net.param_count(),
        last.train_loss,
        last.val_loss.unwrap_or(0.0)
    );

    let probes = nnrust::Matrix::from_vec(5, 1, vec![-3.0, -1.5, 0.0, 1.5, 3.0])?;
    let preds = net.predict(&probes)?;
    for r in 0..probes.rows() {
        let xv = probes.get(r, 0);
        println!(
            "  x={:>5.2} -> pred={:>7.4}, sin(x)={:>7.4}",
            xv,
            preds.get(r, 0),
            xv.sin()
        );
    }
    Ok(())
}

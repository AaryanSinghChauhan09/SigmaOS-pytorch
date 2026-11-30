//! sigmaos-pytorch — SigmaOS model registry/training state CLI
#![forbid(unsafe_code)]
//! Backed by `sigmaos_pytorch::{Hyperparameters, ModelState, PytorchModel, PyTorchRegistry}`.
//! Models persist as JSON under `$XDG_STATE_HOME/sigmaos/pytorch.json`.

use serde::{Deserialize, Serialize};
use sigmaos_pytorch::{Hyperparameters, PyTorchRegistry, PytorchModel};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::exit;

#[derive(Serialize, Deserialize, Default)]
struct State {
    models: Vec<PytorchModel>,
}

fn state_path() -> PathBuf {
    let base = env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let mut p = env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp"));
            p.push(".local/state");
            p
        });
    base.join("sigmaos/pytorch.json")
}

fn load() -> State {
    fs::read_to_string(state_path())
        .ok()
        .and_then(|t| serde_json::from_str::<State>(&t).ok())
        .unwrap_or_default()
}

fn save(s: &State) -> Result<(), String> {
    let path = state_path();
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn registry(s: &State) -> PyTorchRegistry {
    let mut r = PyTorchRegistry::new();
    for m in &s.models {
        r.register(m.clone());
    }
    r
}

fn usage() -> ! {
    eprintln!("usage: sigmaos-pytorch <command> [args]");
    eprintln!("commands:");
    eprintln!("  add <name> <architecture>");
    eprintln!("  hparams <name> <lr> <batch> <epochs> <optimizer>");
    eprintln!("  train <name>");
    eprintln!("  metric <name> <metric> <value>");
    eprintln!("  export <name>");
    eprintln!("  list");
    eprintln!("  get <name>");
    eprintln!("  trained");
    exit(2);
}

fn model_mut<'a>(state: &'a mut State, name: &str) -> Result<&'a mut PytorchModel, String> {
    state
        .models
        .iter_mut()
        .find(|m| m.name == name)
        .ok_or_else(|| format!("model '{name}' not found"))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let mut state = load();
    let result: Result<(), String> = (|| {
        match args[0].as_str() {
            "add" => {
                if args.len() != 3 {
                    return Err("usage: sigmaos-pytorch add <name> <architecture>".into());
                }
                if state.models.iter().any(|m| m.name == args[1]) {
                    return Err(format!("model '{}' already exists", args[1]));
                }
                state.models.push(PytorchModel::new(&args[1], &args[2]));
                save(&state)?;
                println!("model '{}' added", args[1]);
            }
            "hparams" => {
                if args.len() != 6 {
                    return Err(
                        "usage: sigmaos-pytorch hparams <name> <lr> <batch> <epochs> <optimizer>"
                            .into(),
                    );
                }
                let lr: f64 = args[2].parse().map_err(|_| "invalid lr".to_string())?;
                let batch: u32 = args[3].parse().map_err(|_| "invalid batch".to_string())?;
                let epochs: u32 = args[4].parse().map_err(|_| "invalid epochs".to_string())?;
                let hp =
                    Hyperparameters::new(lr, batch, epochs, &args[5]).map_err(|e| e.to_string())?;
                model_mut(&mut state, &args[1])?.set_hyperparameters(hp);
                save(&state)?;
                println!("hyperparameters set for '{}'", args[1]);
            }
            "train" => {
                if args.len() != 2 {
                    return Err("usage: sigmaos-pytorch train <name>".into());
                }
                let m = model_mut(&mut state, &args[1])?;
                m.start_training();
                m.complete_training();
                save(&state)?;
                println!("'{}' trained", args[1]);
            }
            "metric" => {
                if args.len() != 4 {
                    return Err("usage: sigmaos-pytorch metric <name> <metric> <value>".into());
                }
                let v: f64 = args[3].parse().map_err(|_| "invalid value".to_string())?;
                model_mut(&mut state, &args[1])?.log_metric(&args[2], v);
                save(&state)?;
                println!("metric '{}'={v} logged on '{}'", args[2], args[1]);
            }
            "export" => {
                if args.len() != 2 {
                    return Err("usage: sigmaos-pytorch export <name>".into());
                }
                model_mut(&mut state, &args[1])?
                    .export()
                    .map_err(|e| e.to_string())?;
                save(&state)?;
                println!("'{}' exported", args[1]);
            }
            "list" => {
                for m in &state.models {
                    println!(
                        "{} [{}] {:?} metrics={}",
                        m.name,
                        m.architecture,
                        m.state,
                        m.metrics.len()
                    );
                }
                if state.models.is_empty() {
                    println!("(no models)");
                }
            }
            "get" => {
                if args.len() != 2 {
                    return Err("usage: sigmaos-pytorch get <name>".into());
                }
                let r = registry(&state);
                let m = r.get_model(&args[1]).map_err(|e| e.to_string())?;
                println!("name: {}", m.name);
                println!("architecture: {}", m.architecture);
                println!("state: {:?}", m.state);
                if let Some(hp) = &m.hparams {
                    println!("lr: {}", hp.learning_rate);
                    println!("batch_size: {}", hp.batch_size);
                    println!("epochs: {}", hp.epochs);
                    println!("optimizer: {}", hp.optimizer);
                }
                for (k, v) in &m.metrics {
                    println!("metric {}: {v}", k);
                }
            }
            "trained" => {
                for m in registry(&state).trained_models() {
                    println!("{} {:?}", m.name, m.state);
                }
            }
            other => return Err(format!("unknown command: {other}")),
        }
        Ok(())
    })();
    match result {
        Ok(()) => {}
        Err(e) => {
            eprintln!("sigmaos-pytorch: {e}");
            if e.starts_with("unknown command") {
                usage();
            }
            exit(1);
        }
    }
}

import subprocess
import optuna
import sys

def objective(trial):
    # 1. Core Hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    batchsize = trial.suggest_categorical("batchsize", [32,64])
    clip_lr = trial.suggest_float("clip_lr", 1e-5, 1e-2, log=True)
    clip_weight_decay = trial.suggest_float("clip_weight_decay", 1e-5, 1e-2, log=True)
    mm_layers = trial.suggest_categorical("mm_layers", [1, 2])
    text_prompt = trial.suggest_categorical("text_prompt", [3, 8, 16])
    
    # 2. Loss Type & Parameters Search
    loss_type = trial.suggest_categorical("loss_type", [
        "CE", 
        "MSE", 
        "ASL", 
        "BoundaryWeightedMSE", 
        "BoundaryWeightedSmoothL1Loss",
        "BoundaryWeightedClassWeightedLoss"
    ])
    
    # Define parameters based on the chosen loss type
    # train.py expects --loss_params as a tuple string or space-separated depending on how it parses it.
    # Adjust format if your script parses tuples differently (e.g., passing individual args vs string).
    if loss_type in ["BoundaryWeightedMSE", "BoundaryWeightedClassWeightedLoss"]:
        # 3. Loss Parameters Search (threshold, alpha, sigma, beta)
        loss_threshold = trial.suggest_float("loss_threshold", 0.4, 0.6)
        loss_alpha = trial.suggest_float("loss_alpha", 2.0, 4.0)
        loss_sigma = trial.suggest_float("loss_sigma", 0.05, 0.2)
        loss_beta = trial.suggest_float("loss_beta", 0.5, 1.5)
        
        # Format loss params as a string (adjust format if your train.py parses lists differently)
        loss_params_str = f"{loss_threshold},{loss_alpha},{loss_sigma},{loss_beta}"
    else:
        # Default or fallback tuple for losses that might not use all 4 params
        loss_params_str = f"0.5, 3.0, 0.15, 1.0"

    # Construct the training command for the search phase
    cmd = [
        sys.executable, "train.py", "MLW",
        "--lr", str(lr),
        "--weight_decay", str(weight_decay),
        "--batchsize", str(batchsize),
        "--clip_lr", str(clip_lr),
        "--clip_weight_decay", str(clip_weight_decay),
        "--mm_layers", str(mm_layers),
        "--text_prompt", str(text_prompt),
        "--loss_type", loss_type,
        "--loss_params", loss_params_str,
        # Fixed arguments from your requested profile
        "--use_div",
        "--use_vismask",
        "--use_GL",
        "--use_textprompt",
        "--use_mm_former",
        # "--use_tta",
        "--epoch", "25",  # Shorter epochs during search to speed things up
        "--train_split", "train",
        "--valid_split", "val",
        "--early_stop", "10"
    ]
    
    print(f"\n[Trial {trial.number}] Running with Loss: {loss_type} | Params: {loss_params_str}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        # Parse validation metric from your train.py standard output
        # Update "Best Metric:" to match your actual logging output string
        metric_value = None
        for line in result.stdout.splitlines():
            if "Best ma:" in line:
                metric_value = float(line.split(":")[-1].strip())
                break
                
        if metric_value is None:
            metric_value = 0.0  # Fallback if text isn't parsed correctly
            
        return metric_value

    except subprocess.CalledProcessError as e:
        print(f"Trial {trial.number} failed:\n{e.stderr}")
        return float('inf') # Return high loss / bad score on failure

if __name__ == "__main__":
    # Create study (use "minimize" if optimizing loss, or "maximize" if optimizing Accuracy/mAP)
    study = optuna.create_study(direction="minimize") 
    
    print("Starting Hyperparameter & Loss Optimization Search...")
    study.optimize(objective, n_trials=40) # Increase n_trials to explore more loss combinations
    
    best_params = study.best_params
    print("\n====================")
    print("Best Configuration Found:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    print("====================\n")
    
    # Reconstruct the best loss_params string for the final training run
    best_loss_type = best_params["loss_type"]
    if best_loss_type in ["BoundaryWeightedMSE", "BoundaryWeightedClassWeightedLoss"]:
        best_loss_params = f"({best_params[f'{best_loss_type}_thresh']},{best_params[f'{best_loss_type}_alpha']},{best_params[f'{best_loss_type}_sigma']},{best_params[f'{best_loss_type}_beta']})"
    else:
        best_loss_params = "(0.5, 3.0, 0.15, 1.0)"

    # Rerun final training on 'trainval' split with best options found
    print(f"Rerunning training with best loss ({best_loss_type}) on 'trainval' split...")
    
    final_cmd = [
        sys.executable, "train.py", "MLW",
        "--lr", str(best_params["lr"]),
        "--weight_decay", str(best_params["weight_decay"]),
        "--batchsize", str(best_params["batchsize"]),
        "--clip_lr", str(best_params["clip_lr"]),
        "--clip_weight_decay", str(best_params["clip_weight_decay"]),
        "--mm_layers", str(best_params["mm_layers"]),
        "--text_prompt", str(best_params["text_prompt"]),
        "--loss_type", best_loss_type,
        "--loss_params", best_loss_params,
        # Your target configuration template
        "--use_div",
        "--use_vismask",
        "--use_GL",
        "--use_textprompt",
        "--use_mm_former",
        # "--use_tta",
        "--epoch", "40",
        "--train_split", "trainval",
        "--valid_split", "test",
        "--early_stop", "-1"
    ]
    
    print(f"Final Command: {' '.join(final_cmd)}")
    subprocess.run(final_cmd, check=True)
    print("Final training completed successfully!")
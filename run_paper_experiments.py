"""Train every CLIMAT result in the paper: the full model with seed 2026 for the main tables, then
11 configurations x 3 seeds for the ablations.

    python run_paper_experiments.py --dry_run             # list the runs
    python run_paper_experiments.py --gpus 0 1            # one run at a time on each GPU
    python run_paper_experiments.py --gpus 0 0 1 1        # two at a time on each GPU

Finished runs (those with results.json) are skipped, so the script can be restarted. Options after
"--" are passed to every train.py call.

To move work to another machine, give --only there and add the variant names (such as div_16) to
logs/<name>_skip.txt here. The file is read before each run starts.
"""
import argparse
import os
import subprocess
import sys
import threading
import time

MAIN_SEED = 2026  # main tables, one run of the full model on each dataset
SEEDS = [42, 123, 605]  # ablations
NO_REGION = ["--no-use_div", "--no-use_vismask"]
GROUPS = [
    [("transient", "full", []), ("MLW", "full", [])],
    [("transient", "no_text_prompt", ["--no-use_textprompt"]),
     ("transient", "no_region_aware", NO_REGION),
     ("transient", "linear_head", ["--no-use_mm_former"]),
     ("MLW", "no_region_aware", NO_REGION)],
    [("transient", f"div_{n}", ["--div_num", str(n)]) for n in (2, 8, 3, 5, 16)],
]


def all_runs():
    yield from ((*config, MAIN_SEED) for config in GROUPS[0])
    for group_index, group in enumerate(GROUPS):
        if group_index < 2:
            yield from ((*config, seed) for seed in SEEDS for config in group)
        else:  # finish all seeds of one region count before starting the next
            yield from ((*config, seed) for config in group for seed in SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", nargs="+", default=["0"], help="One entry per run to keep going at once")
    parser.add_argument("--name", default="paper", help="Results go to logs/<dataset>/<name>/<run>")
    parser.add_argument("--only", nargs="+", help="Variants to run, such as full div_2 (default: all)")
    parser.add_argument("--dry_run", action="store_true")
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    options = parser.parse_args(argv)

    queue = []
    for dataset, variant, flags, seed in all_runs():
        if options.only and variant not in options.only:
            continue
        experiment = f"{options.name}/{variant}_seed{seed}"
        done = os.path.exists(os.path.join("logs", dataset, experiment, "results.json"))
        command = [sys.executable, "train.py", dataset, "--seed", str(seed), "--experiment_name", experiment, *flags, *extra]
        print(f"{'done' if done else 'todo'}  {' '.join(command[1:])}")
        if not done:
            queue.append((dataset, variant, experiment, command))
    print(f"{len(queue)} runs to do")
    if options.dry_run:
        return

    skip_file = os.path.join("logs", f"{options.name}_skip.txt")
    lock, failed = threading.Lock(), []

    def worker(gpu):
        while True:
            with lock:
                if not queue:
                    return
                dataset, variant, experiment, command = queue.pop(0)
            if os.path.exists(skip_file) and variant in open(skip_file).read().split():
                print(f"skipped {dataset} {experiment}, listed in {skip_file}", flush=True)
                continue
            folder = os.path.join("logs", dataset, experiment)
            os.makedirs(folder, exist_ok=True)
            start = time.time()
            print(f"{time.strftime('%m-%d %H:%M')}  GPU {gpu}  start   {dataset} {experiment}", flush=True)
            with open(os.path.join(folder, "console.txt"), "a") as console:
                code = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}).returncode
            if code:
                failed.append(experiment)
            print(f"{time.strftime('%m-%d %H:%M')}  GPU {gpu}  {'FAILED' if code else 'finished'}  {dataset} {experiment}"
                  f"  {(time.time() - start) / 60:.0f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in options.gpus]
    for thread in threads:
        thread.start()
        time.sleep(5)
    for thread in threads:
        thread.join()
    print(f"All runs ended. Failed: {failed or 'none'}")


if __name__ == "__main__":
    main()

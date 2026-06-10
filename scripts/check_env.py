from __future__ import annotations

import importlib
import sys


REQUIRED_MODULES = ["numpy", "torch", "torchvision", "cv2", "yaml", "omegaconf"]
OPTIONAL_MODULES = ["habitat_sim", "habitat"]


def _import_and_version(module_name: str) -> tuple[bool, str]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover - diagnostic script
        return False, str(exc)

    version = getattr(module, "__version__", "unknown")
    return True, str(version)


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print()

    missing_required: list[str] = []

    print("Core Python stack:")
    for module_name in REQUIRED_MODULES:
        ok, detail = _import_and_version(module_name)
        if ok:
            print(f"  [OK]   {module_name:<12} {detail}")
        else:
            missing_required.append(module_name)
            print(f"  [ERR]  {module_name:<12} {detail}")

    print()
    print("Habitat stack:")
    for module_name in OPTIONAL_MODULES:
        ok, detail = _import_and_version(module_name)
        if ok:
            print(f"  [OK]   {module_name:<12} {detail}")
        else:
            print(f"  [TODO] {module_name:<12} {detail}")
            if module_name == "habitat_sim" and "libllvmlite.so" in detail:
                print("         Hint: launch Habitat through `./scripts/run_clean_python.sh` so the")
                print("         current conda env's `lib` path is preferred over system libraries.")

    if missing_required:
        print()
        print("Missing required Python packages.")
        print("Create the conda env with `conda env create -f environment.yml`, run `pip install -e .`,")
        print("and then install PyTorch with:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
        return 1

    print()
    print("Core environment looks good.")
    print("Recommended stable PyTorch install:")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
    print("If `habitat_sim` is missing, install it with:")
    print("  conda install habitat-sim withbullet headless -c conda-forge -c aihabitat-nightly")
    print("If you want Habitat-Lab as well, clone its stable branch and run:")
    print("  pip install -e external/habitat-lab/habitat-lab")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

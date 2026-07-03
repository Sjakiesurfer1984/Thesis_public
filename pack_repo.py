import os

# Folders to ignore by NAME anywhere in the tree.
# NOTE: "data" is deliberately NOT here. A bare "data" ignore also matched
# src/common/data (the source module), silently dropping it from every
# codebase.txt and therefore every zip, which broke the build repeatedly.
# The real target is the top-level data/ folder of downloaded market files,
# handled by IGNORE_PATHS below instead.
IGNORE_DIRS = {
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    ".env",
    ".idea",
    ".vscode",
    "node_modules",
    "logs",
    "docs",
    "tests",
    "codebase.txt",
    "uv.lock",
    ".dependencygraph",
    "out",
}

# Folders to ignore by PATH (relative to repo root). These skip a specific
# location without matching same-named folders elsewhere. This is how the
# top-level data/ of bulky market files is excluded while src/common/data
# (source code) is kept.
IGNORE_PATHS = {
    os.path.normpath("./data"),
    os.path.normpath("./azure_results"),
    os.path.normpath("./local_results"),
}
ALLOWED_EXTENSIONS = {".py", ".sh", ".md", ".json", ".yaml", ".yml", ".ini", ".ps1", ".bat", ".txt", ".ps", ".toml", ".csv", ".example"}

# Files with no extension (or a leading dot) that must still be packed.
# Dockerfile going missing from codebase.txt is exactly how zips rebuilt
# from it ended up unable to docker build.
ALLOWED_FILENAMES = {"Dockerfile", ".gitignore", ".env.azure.example"}

with open("codebase.txt", "w", encoding="utf-8") as outfile:
    for root, dirs, files in os.walk("."):
        # Skip ignored directories by name, and by exact path.
        dirs[:] = [
            d for d in dirs
            if d not in IGNORE_DIRS
            and os.path.normpath(os.path.join(root, d)) not in IGNORE_PATHS
        ]

        for file in files:
            if file in ALLOWED_FILENAMES or any(file.endswith(ext) for ext in ALLOWED_EXTENSIONS):
                filepath = os.path.join(root, file)
                if filepath == "./pack_repo.py":
                    continue

                outfile.write(f"\n{'=' * 60}\n")
                outfile.write(f"FILE: {filepath}\n")
                outfile.write(f"{'=' * 60}\n\n")

                try:
                    with open(filepath, "r", encoding="utf-8") as infile:
                        outfile.write(infile.read() + "\n")
                except Exception as e:
                    outfile.write(f"[Error reading file: {e}]\n")

print("Finished! Upload codebase.txt to the AI.")











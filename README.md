## DVRPTW

### How to modify and deploy PyVRP changes

### 0. Clone the PyVRP repository

If you haven't already, clone the PyVRP repository to your local machine:


## Clone with Submodules

This repository uses Git submodules (e.g. `PyVRP`).  
To clone it including all submodules, run:

```
git clone --recurse-submodules git@gitlab.informatik.uni-bonn.de:coan/lehre/pg/ws24-ga/dvrptw.git
````

### 1. Activate your Python virtual environment (preferably inside your project folder)

```
source /home/name/.virtualenvs/dvrptw/bin/activate
```

### 2. Install a compatible `pyparsing` version

There are compatibility issues between `docblock` and newer `pyparsing` versions. Install the recommended version:

```
pip install pyparsing==3.0.9
```

### 3. Install PyVRP in editable mode

This installs PyVRP so that your local changes take effect immediately without a full reinstall:

```
PIP_NO_BUILD_ISOLATION=1 pip install -e .
```

* `PIP_NO_BUILD_ISOLATION=1` disables isolated build environments.
* `-e` enables editable (development) mode.

### 4. Make your changes

* Edit any C++ or Python files inside `PyVRP/pyvrp/cpp/` or `PyVRP/pyvrp/`.
* To clean the build, if needed, run:

```
rm -rf build
```

and repeat step 3.

---

## Test your changes

* Run unit tests or your own scripts to verify your modifications.
* Use the activated virtual environment to ensure the correct PyVRP version is used.

---

## Additional notes

* Make sure all build dependencies like `meson`, `ninja`, and `cmake` are installed.
* Use Python version 3.10 or higher.
* If working in WSL, consider configuring your IDE (e.g. PyCharm) to use the WSL Python interpreter.

```
```

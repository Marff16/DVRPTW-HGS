## DVRPTW

### How to modify and deploy PyVRP changes

### 0. Clone the repository

Clone the DVRPTW repository to your local machine:

```

git clone [git@gitlab.informatik.uni-bonn.de](mailto:git@gitlab.informatik.uni-bonn.de)\:coan/lehre/pg/ws24-ga/dvrptw\.git
cd dvrptw

```

### 1. Initialize submodules

This repository uses Git submodules (e.g. `PyVRP`).  
After cloning, run:

```

git submodule update --init --recursive

```

This ensures that all submodules are properly initialized and updated.

---

### 2. Activate your Python virtual environment (preferably inside your project folder)

```

source /home/name/.virtualenvs/dvrptw/bin/activate

```

### 3. Install a compatible `pyparsing` version

There are compatibility issues between `docblock` and newer `pyparsing` versions. Install the recommended version:

```

pip install pyparsing==3.0.9

```

### 4. Install PyVRP in editable mode

This installs PyVRP so that your local changes take effect immediately without a full reinstall:

```

PIP\_NO\_BUILD\_ISOLATION=1 pip install -e .

```

* `PIP_NO_BUILD_ISOLATION=1` disables isolated build environments.  
* `-e` enables editable (development) mode.  

### 5. Make your changes

* Edit any C++ or Python files inside `PyVRP/pyvrp/cpp/` or `PyVRP/pyvrp/`.  
* To clean the build, if needed, run:

```

rm -rf build

```

and repeat step 4.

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

Installation
============

Choose the desktop download for a bundled application, or a Python installation
for the library, CLI, and optional GUI. The commands for PyPI below apply to
versions published there. If the version you need is unavailable, use
:ref:`source-installation`.

Desktop application
-------------------

Download the **Windows x64** installer or **macOS Apple Silicon** disk image
from `GitHub Releases <https://github.com/BenHuddart/asymmetry/releases/latest>`__.
These applications include Python, GUI dependencies, and their HDF4 runtime.
Open **Asymmetry** from the Windows Start menu; on macOS, drag it to
**Applications** and launch it there. The macOS desktop app requires macOS 14
or later. Linux and Intel Mac users can use a Python installation.

The desktop download does not install the ``asymmetry`` CLI on ``PATH``.
For scripting or an AI coding agent, use the Python or pipx route below.

.. _installation-methods:

Python installation
-------------------

Asymmetry requires Python 3.11 or later. Clean Linux wheel installations are
checked on Python 3.11, 3.12, 3.13, and 3.14 with constrained and ordinary
dependency resolution. The checks exercise core, GUI with HDF5/ROOT, headless agent, and
full end-user profiles; they do not certify every platform, optional runtime,
or newer interpreter.

Create a virtual environment with one of these tested Python versions. If your
system calls Python 3 ``python3``, use that name for this command:

.. code-block:: bash

   python -m venv .venv

Activate it on Linux or macOS:

.. code-block:: bash

   source .venv/bin/activate

On Windows PowerShell:

.. code-block:: powershell

   .venv\Scripts\Activate.ps1

For a published release, install the full end-user Python feature set and launch:

.. code-block:: bash

   python -m pip install "asymmetry[all]"
   asymmetry-gui

The ``all`` extra includes the GUI, supported file readers, headless plotting,
and GLE script generation. It excludes development tools and CUDA. Native HDF4
libraries, the external GLE compiler, and GPU drivers have separate requirements
under :ref:`external-programs-and-runtimes`.

For the core library and CLI alone:

.. code-block:: bash

   python -m pip install asymmetry
   asymmetry --help

For the GUI with modern NeXus and ROOT readers:

.. code-block:: bash

   python -m pip install "asymmetry[gui,hdf5,root]"
   asymmetry-gui

Continue with :doc:`quickstart` to download and fit one ISIS run.
That walkthrough needs the ``gui`` and ``hdf5`` extras, both included in ``all``.

Optional dependencies
~~~~~~~~~~~~~~~~~~~~~

Extras can be combined inside the quoted brackets. Choose the file readers
that your acquisitions need alongside the ``gui`` extra. On macOS, the GUI extra
requires macOS 14 or later. On Windows and Linux, it selects PySide6 >= 6.5
and < 6.13. Qt 6.12 supports Windows 10 version 1809 or later and Windows 11
on x64 (`Qt platform support <https://doc.qt.io/qt-6.12/windows.html>`_).
On Linux, PySide6 6.10 and later binary wheels require glibc 2.34 or later
on ``x86_64``, such as Ubuntu 22.04, and glibc 2.39 or later on ``aarch64``.
Older compatible ``x86_64`` systems resolve an earlier wheel in the range on
Python 3.13 or earlier; Python 3.14 needs the glibc versions above.

.. list-table:: Installation extras
   :class: installation-extras
   :header-rows: 1
   :widths: 25 35 40

   * - Extra
     - Provides
     - Python dependencies
   * - ``all``
     - All ordinary end-user features
     - GUI, readers, headless plots, and GLE support
   * - ``gui``
     - Desktop interface
     - PySide6 (6.12.1 on macOS, >= 6.5 and < 6.13 on Windows and Linux)
       and Matplotlib
   * - ``agent``
     - Headless plots and HDF5 loading
     - Matplotlib and h5py
   * - ``hdf5``
     - HDF5 NeXus reading and writing
     - h5py
   * - ``hdf4``
     - Legacy HDF4 NeXus reading
     - pyhdf
   * - ``root``
     - Supported μSR ROOT reading
     - uproot
   * - ``gle``
     - GLE script generation
     - gleplot
   * - ``gpu``
     - Optional CUDA MaxEnt acceleration
     - CUDA-13 CuPy wheel with CUDA components
   * - ``dev``
     - Tests, lint, and documentation tools
     - pytest, Ruff, Sphinx, and supporting tools

The core dependencies are NumPy >= 1.24, < 2.6; SciPy >= 1.10, < 1.18;
and iminuit >= 2.0, < 3. iminuit uses Numba if you install it yourself; if fits
then fail with ``iminuit import error: Numba needs NumPy ...``, upgrade Numba or
remove it with ``python -m pip uninstall numba``. Minimum dependency versions are
distinct from the versions exercised by clean-install checks. Format support also
depends on the acquisition layout described in :doc:`/reference/loading_data`.

.. _external-programs-and-runtimes:

External programs and runtimes
------------------------------

HDF4
~~~~

For a published release, add the legacy NeXus reader with:

.. code-block:: bash

   python -m pip install "asymmetry[hdf4]"

Binary-wheel availability depends on the Python version, operating system, and
architecture. If pip needs to build pyhdf from source, its HDF4 libraries and
build dependencies must be installed; see the
`pyhdf installation guide <https://fhs.github.io/pyhdf/install.html>`__.
On macOS, the pyhdf versions selected by ``constraints.txt`` have no Python 3.14
wheel, and pyhdf has no Linux ``aarch64`` wheels. Without a build, use
Python 3.13 or earlier on macOS, or install ``asymmetry[gui,hdf5,root]``,
which omits the HDF4 reader.

The pyhdf 0.11.7 wheels for Windows x64 bundle the HDF4 runtime. If your
Windows build of pyhdf needs external DLLs, install conda-forge's ``hdf4``
package and point ``ASYMMETRY_HDF4_DLL_DIR`` at the directory containing
``hdf.dll`` and ``mfhdf.dll``. The desktop installers bundle this runtime.
See :doc:`/reference/loading_data` for supported containers and the
missing-reader diagnostic. If you only need HDF5 and ROOT,
``asymmetry[gui,hdf5,root]`` installs those readers.

GLE
~~~

GLE is optional. **Export figure…** writes PDF, SVG and PNG figures with matplotlib, which
the ``gui`` extra and the desktop installers include. GLE is needed only for the **Export to
GLE…** and **Export GLE** menu entries, which also write EPS. The ``gle`` extra installs the
Python script generator that they use:

.. code-block:: bash

   python -m pip install "asymmetry[gle]"

Compiling scripts to PDF or EPS also needs the external
`GLE program <https://glx.sourceforge.io/>`__ and its supporting runtime.
Cairo is needed for overlapping translucent fills and SVG output. Without the
compiler, scripts and sidecar data can still be written and compiled later.

The GLE executable must be on ``PATH`` or selected through
**Setup → GLE Setup…**. In a frozen macOS application, Asymmetry also checks the
standard Homebrew, MacPorts, and QGLE locations. The setup dialog runs the
chosen executable to verify it before saving the path.

CUDA
~~~~

GPU acceleration is opt-in and is not part of ``all``:

.. code-block:: bash

   python -m pip install "asymmetry[gpu]"

This selects ``cupy-cuda13x[ctk]``. For a CUDA-12 installation, install Asymmetry
without ``gpu`` and select the alternative CuPy wheel:

.. code-block:: bash

   python -m pip install asymmetry "cupy-cuda12x[ctk]>=13.0"

Choose one CuPy CUDA variant, rather than installing both. A compatible NVIDIA
GPU and driver are required; see the
`CuPy installation guide <https://docs.cupy.dev/en/stable/install.html>`__
and :ref:`maxent-gpu-acceleration` for the supported backend settings.

CLI and AI coding agents
------------------------

The ``agent`` extra adds headless plots and HDF5 loading to the core CLI.
For a published release, pipx can keep its environment separate:

.. code-block:: bash

   pipx install "asymmetry[agent]"
   asymmetry --help
   asymmetry skill install                  # Codex and Antigravity
   asymmetry skill install --agent claude   # Claude Code
   asymmetry skill check

Use ``agent,hdf4`` or ``agent,root`` when those readers are needed. If Asymmetry
is already installed in your activated virtual environment, use its
``asymmetry`` command directly; a second pipx installation is unnecessary.
See :doc:`/reference/agent_workflow` for skill upgrades and restart requirements,
and :doc:`/reference/cli` for the command reference.

.. _source-installation:

Source installation
-------------------

Use this route for development versions or when the requested release is not
available on PyPI. Install Git, then, in an activated Python environment:

.. code-block:: bash

   git clone https://github.com/BenHuddart/asymmetry.git
   cd asymmetry
   python -m pip install -c constraints.txt ".[all]"
   asymmetry-gui

The checkout's ``constraints.txt`` restricts versions of requested dependencies;
it does not install every package it lists. PyPI commands use the distribution's
own dependency declarations without requiring a checkout or that file.
Replace ``.[all]`` with ``.`` for the core, or ``.[agent]`` for headless plotting
and HDF5 loading; other extras use the same bracket syntax.

An alternative source installation uses pip directly with Git:

.. code-block:: bash

   python -m pip install "asymmetry[all] @ git+https://github.com/BenHuddart/asymmetry.git"

For a contributor installation from the checkout:

.. code-block:: bash

   python -m pip install -c constraints.txt -e ".[all,dev]"

See :doc:`/contributing` for the harness, source documentation builds, and
contribution workflow.

Verifying installation
----------------------

.. code-block:: python

   import asymmetry
   print(asymmetry.__version__)

   from asymmetry.core import workflow
   from asymmetry.core.fitting.models import exponential_relaxation
   print(exponential_relaxation(0.0, A0=25.0, Lambda=0.7, baseline=5.0))
   # 30.0

The core install also provides CLI help:

.. code-block:: bash

   asymmetry --help
   python -m asymmetry fit --help

After installing the ``gui`` or ``all`` extra, ``asymmetry-gui`` launches the
application.

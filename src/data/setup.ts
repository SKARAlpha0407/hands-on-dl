/**
 * The words and commands of the setup page. A command is for a terminal; Python code is never written
 * here, it comes from labs/cheatsheet/. `see` says what the reader should see when a step worked.
 *
 * Checked in December 2026. Which builds exist: pypi.org, for torch 2.16.0 and tensorflow 2.22.1 on
 * Python 3.11. What was run on a Mac with an M2: python3.11 -m venv, the installation with pip, the check, and
 * the steps in `notebook` with VS Code 1.147 and a course notebook, where every cell ran. Python itself came from
 * uv there, so nobody has tried the steps with Homebrew or python.org. The page says so under "What we tried
 * ourselves". Change both together.
 *
 * Texts may hold `code` and [links](/setup/), which Inline.astro turns into markup.
 */
export interface Step { title: string; text?: string; command?: string; see?: string; after?: string }
export interface System { id: 'macos' | 'windows' | 'linux' | 'colab'; name: string; needs: string; steps: Step[] }

const FILES = 'Get the course files and open a terminal in their folder. Every command below runs there.';

/** {repo} becomes owner/name when the site knows its repository; steps with {files} change with it too. */
export const systems: readonly System[] = [
  {
    id: 'macos', name: 'macOS',
    needs: 'You need a Mac with an Apple chip (M1 or newer) and macOS 14 or newer. PyTorch 2.16 and TensorFlow 2.22 are not published for Macs with an Intel chip, so use Colab there.',
    steps: [
      { title: 'Check your Mac', text: 'Open the Terminal app and type:', command: 'uname -m\nsw_vers -productVersion', see: 'arm64, and a version that starts with 14 or a higher number.' },
      { title: 'Install Python 3.11', text: 'With Homebrew, use the first line. Without it, download the macOS installer [from python.org](https://www.python.org/downloads/release/python-3119/) and run it. Then check with the second line.', command: 'brew install python@3.11\npython3.11 --version', see: 'Python 3.11, followed by a dot and another number.' },
      { title: 'Get the course files', text: FILES, command: '{clone}' },
      { title: 'Make a virtual environment', text: 'This is a private folder for the packages of this course, so that they cannot get in the way of anything else.', command: 'python3.11 -m venv .venv\nsource .venv/bin/activate\npython --version', see: 'Python 3.11 again, and (.venv) in front of your prompt.', after: 'Type the second line again whenever you open a new terminal.' },
      { title: 'Install the packages', text: 'PyTorch and TensorFlow alone are a download of about 370 MB. Everything together takes up less than 3 GB.', command: 'python -m pip install -r requirements.txt', see: 'A last line that begins with Successfully installed.' },
    ],
  },
  {
    id: 'windows', name: 'Windows',
    needs: 'You need 64-bit Windows on an Intel or AMD processor. PyTorch 2.16 and TensorFlow 2.22 are not published for Windows on ARM with Python 3.11, so use Colab there.',
    steps: [
      { title: 'Install Python 3.11', text: 'Download the Windows installer (64-bit) for Python 3.11.9 [from python.org](https://www.python.org/downloads/release/python-3119/) and run it. Then open PowerShell and check:', command: 'py -V:3.11 --version', see: 'Python 3.11.9.' },
      { title: 'Install the Visual C++ Redistributable', text: 'TensorFlow needs [this package from Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).' },
      { title: 'Get the course files', text: FILES + ' A short path such as `C:\\dl` avoids trouble with very long file names.', command: '{clone}' },
      { title: 'Make a virtual environment', text: 'This is a private folder for the packages of this course, so that they cannot get in the way of anything else.', command: 'py -V:3.11 -m venv .venv\n.venv\\Scripts\\Activate.ps1\npython --version', see: 'Python 3.11.9 again, and (.venv) in front of your prompt.', after: 'If PowerShell refuses to run the second line, leave it out and write `.venv\\Scripts\\python` wherever this page says `python`.' },
      { title: 'Install the packages', text: 'PyTorch and TensorFlow alone are a download of about 510 MB.', command: 'python -m pip install -r requirements.txt', see: 'A last line that begins with Successfully installed.' },
    ],
  },
  {
    id: 'linux', name: 'Linux',
    needs: 'You need a 64-bit system, on Intel, AMD or ARM, such as Ubuntu 20.04 or anything newer. These steps also work inside WSL on Windows.',
    steps: [
      { title: 'Look for Python 3.11', command: 'python3.11 --version', see: 'Python 3.11, followed by a dot and another number. If the command is not found, that is fine: see step 3.' },
      { title: 'Get the course files', text: FILES, command: '{clone}' },
      { title: 'Make a virtual environment', text: 'This is a private folder for the packages of this course. On Debian 12, install the package `python3.11-venv` first.', command: 'python3.11 -m venv .venv\nsource .venv/bin/activate\npython --version', see: 'Python 3.11 again, and (.venv) in front of your prompt.', after: 'Without Python 3.11, install uv and use this in place of the first line. It fetches Python 3.11 for you: `uv venv --seed --python 3.11`' },
      { title: 'Install the packages', text: 'The second address offers a PyTorch build without graphics card support, which saves more than 2 GB. Leave it out if you have an NVIDIA card and want to use it.', command: 'python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu', see: 'A last line that begins with Successfully installed.' },
    ],
  },
  {
    id: 'colab', name: 'Colab',
    needs: 'You need a browser and a Google account. Colab runs notebooks on a computer at Google, free of charge within limits. It suits the labs. The assignments come with tests that expect the course files, so do those on your own computer.',
    steps: [
      { title: 'Open a lab', text: '{colab}' },
      { title: 'Run the first cell', text: 'It installs the versions that this course was run with, so expect a download. If Colab asks you to restart the session, do that, and then run every cell again.' },
      { title: 'Check the versions', text: 'Run the block below for your framework in a new cell. The numbers should match the ones you see here. PyTorch may add letters after a plus sign.' },
      { title: 'Save your own copy', text: 'Choose File, then Save a copy in Drive. Colab deletes its computer when you leave it alone for a while, and a session lasts 12 hours at most.' },
    ],
  },
];

export interface Trouble { message: string; means: string; fix: string }
export const troubles: readonly Trouble[] = [
  { message: "ModuleNotFoundError: No module named 'torch'", means: 'You are using a Python that does not have the packages. Usually the virtual environment is not active in this terminal.', fix: 'Activate it again, as in the step about the virtual environment, and check that `(.venv)` is in front of your prompt.' },
  { message: 'Could not find a version that satisfies the requirement torch==2.16.0', means: 'There is no build of PyTorch for this Python or this computer. Python may be too old, or your Mac has an Intel chip.', fix: 'Run `python --version`. If it is not 3.11, delete the `.venv` folder and make it again with Python 3.11.' },
  { message: 'command not found: python3.11', means: 'Python 3.11 is not installed, or the terminal was open while you installed it.', fix: 'Open a new terminal and try again. If that does not help, install Python 3.11.' },
  { message: 'running scripts is disabled on this system', means: 'PowerShell is set up not to run any script, and the line that activates the environment is one.', fix: 'You do not need to change that setting. Write `.venv\\Scripts\\python` wherever this page says `python`.' },
];

/** Opening a lab on your own computer. The names of the buttons are the ones in VS Code 1.147. */
export const notebook: readonly Step[] = [
  { title: 'Install VS Code', text: 'It is a free editor from Microsoft: [download it](https://code.visualstudio.com/download). Then open its Extensions view and install two extensions, Python and Jupyter, both by Microsoft. If you already use another program that opens notebooks, that works as well.' },
  { title: 'Open the folder of the course', text: 'Choose File, then Open Folder. VS Code asks whether you trust the folder, or says Restricted Mode at the top, because a notebook is a program. Say yes, or press Manage and then Trust. Until then it runs nothing.' },
  { title: 'Open a notebook', text: 'They are in `public/notebooks`. If you downloaded one from a lesson page, move it into the folder of the course first, so that VS Code finds the environment you made.' },
  { title: 'Choose the Python of the course', text: 'Press Select Kernel at the top right, then Python Environments, then the line that begins with `.venv`.' },
  { title: 'Run it', text: 'Press Run All at the top, or the arrow next to one cell. Change a number, guess what will happen, and run that cell again.', see: 'A green tick under each cell, and the same kind of output as on the lesson page.' },
];

export const sources = [
  { title: 'Python 3.11.9 installers', url: 'https://www.python.org/downloads/release/python-3119/' },
  { title: 'Python: virtual environments', url: 'https://docs.python.org/3/library/venv.html' },
  { title: 'PyTorch: get started', url: 'https://pytorch.org/get-started/locally/' },
  { title: 'TensorFlow: install with pip', url: 'https://www.tensorflow.org/install/pip' },
  { title: 'Microsoft: Visual C++ Redistributable', url: 'https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist' },
  { title: 'Microsoft: install WSL', url: 'https://learn.microsoft.com/en-us/windows/wsl/install' },
  { title: 'VS Code: Jupyter notebooks', url: 'https://code.visualstudio.com/docs/datascience/jupyter-notebooks' },
  { title: 'uv: environments', url: 'https://docs.astral.sh/uv/pip/environments/' },
  { title: 'Colab: questions and answers', url: 'https://research.google.com/colaboratory/faq.html' },
] as const;

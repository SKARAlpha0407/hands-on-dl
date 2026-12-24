/**
 * The words and commands of the setup page. A command is for a terminal; Python code is never written
 * here, it comes from labs/cheatsheet/. `see` says what the reader should see when a step worked.
 *
 * Checked in December 2026. Which builds exist: pypi.org, for torch 2.16.0 and tensorflow 2.22.1 on
 * Python 3.11. The macOS steps up to the installation, and the check, were run on a Mac with an M2.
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
      { title: 'Install Python 3.11', text: 'With Homebrew, use the first line. Without it, download the macOS installer from python.org. Then check:', command: 'brew install python@3.11\npython3.11 --version', see: 'Python 3.11, followed by a dot and another number.' },
      { title: 'Get the course files', text: FILES, command: '{clone}' },
      { title: 'Make a virtual environment', text: 'This is a private folder for the packages of this course, so that they cannot get in the way of anything else.', command: 'python3.11 -m venv .venv\nsource .venv/bin/activate\npython --version', see: 'Python 3.11 again, and (.venv) in front of your prompt.', after: 'Type the second line again whenever you open a new terminal.' },
      { title: 'Install the packages', text: 'PyTorch and TensorFlow alone are a download of about 370 MB. Everything together takes up less than 3 GB.', command: 'python -m pip install -r requirements.txt', see: 'A last line that begins with Successfully installed.' },
    ],
  },
  {
    id: 'windows', name: 'Windows',
    needs: 'You need 64-bit Windows on an Intel or AMD processor. PyTorch 2.16 and TensorFlow 2.22 are not published for Windows on ARM with Python 3.11, so use Colab there.',
    steps: [
      { title: 'Install Python 3.11', text: 'Download the Windows installer (64-bit) for Python 3.11.9 from python.org and run it. Then open PowerShell and check:', command: 'py -V:3.11 --version', see: 'Python 3.11.9.' },
      { title: 'Install the Visual C++ Redistributable', text: 'TensorFlow needs this package from Microsoft. The link is at the end of this page.' },
      { title: 'Get the course files', text: `${FILES} A short path such as C:\\dl avoids trouble with very long file names.`, command: '{clone}' },
      { title: 'Make a virtual environment', text: 'This is a private folder for the packages of this course, so that they cannot get in the way of anything else.', command: 'py -V:3.11 -m venv .venv\n.venv\\Scripts\\Activate.ps1\npython --version', see: 'Python 3.11.9 again, and (.venv) in front of your prompt.', after: 'If PowerShell refuses to run the second line, leave it out and write .venv\\Scripts\\python wherever this page says python.' },
      { title: 'Install the packages', text: 'PyTorch and TensorFlow alone are a download of about 510 MB.', command: 'python -m pip install -r requirements.txt', see: 'A last line that begins with Successfully installed.' },
    ],
  },
  {
    id: 'linux', name: 'Linux',
    needs: 'You need a 64-bit system, on Intel, AMD or ARM, such as Ubuntu 20.04 or anything newer. These steps also work inside WSL on Windows.',
    steps: [
      { title: 'Look for Python 3.11', command: 'python3.11 --version', see: 'Python 3.11, followed by a dot and another number. If the command is not found, that is fine: see step 3.' },
      { title: 'Get the course files', text: FILES, command: '{clone}' },
      { title: 'Make a virtual environment', text: 'This is a private folder for the packages of this course. On Debian 12, install the package python3.11-venv first.', command: 'python3.11 -m venv .venv\nsource .venv/bin/activate\npython --version', see: 'Python 3.11 again, and (.venv) in front of your prompt.', after: 'Without Python 3.11, install uv and use this in place of the first line. It fetches Python 3.11 for you: uv venv --seed --python 3.11' },
      { title: 'Install the packages', text: 'The second address offers a PyTorch build without graphics card support, which saves more than 2 GB. Leave it out if you have an NVIDIA card and want to use it.', command: 'python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu', see: 'A last line that begins with Successfully installed.' },
    ],
  },
  {
    id: 'colab', name: 'Colab',
    needs: 'You need a browser and a Google account. Colab runs notebooks on a computer at Google, free of charge within limits. It suits the labs. The assignments come with tests that expect the course files, so do those on your own computer.',
    steps: [
      { title: 'Open a lab', text: '{colab}' },
      { title: 'Check the versions', text: 'PyTorch and TensorFlow are there already. Run the two blocks below in a cell to see which versions. They may differ from the ones this course was run with, and then a result can differ a little too.' },
      { title: 'Save your own copy', text: 'Choose File, then Save a copy in Drive. Colab deletes its computer when you leave it alone for a while, and a session lasts 12 hours at most.' },
    ],
  },
];

export interface Trouble { message: string; means: string; fix: string }
export const troubles: readonly Trouble[] = [
  { message: "ModuleNotFoundError: No module named 'torch'", means: 'You are using a Python that does not have the packages. Usually the virtual environment is not active in this terminal.', fix: 'Activate it again, as in the step about the virtual environment, and check that (.venv) is in front of your prompt.' },
  { message: 'Could not find a version that satisfies the requirement torch==2.16.0', means: 'There is no build of PyTorch for this Python or this computer. Python may be too old, or your Mac has an Intel chip.', fix: 'Run python --version. If it is not 3.11, delete the .venv folder and make it again with Python 3.11.' },
  { message: 'command not found: python3.11', means: 'Python 3.11 is not installed, or the terminal was open while you installed it.', fix: 'Open a new terminal and try again. If that does not help, install Python 3.11.' },
  { message: 'running scripts is disabled on this system', means: 'PowerShell is set up not to run any script, and the line that activates the environment is one.', fix: 'You do not need to change that setting. Write .venv\\Scripts\\python wherever this page says python.' },
];

export const sources = [
  { title: 'Python 3.11.9 installers', url: 'https://www.python.org/downloads/release/python-3119/' },
  { title: 'Python: virtual environments', url: 'https://docs.python.org/3/library/venv.html' },
  { title: 'PyTorch: get started', url: 'https://pytorch.org/get-started/locally/' },
  { title: 'TensorFlow: install with pip', url: 'https://www.tensorflow.org/install/pip' },
  { title: 'Microsoft: Visual C++ Redistributable', url: 'https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist' },
  { title: 'Microsoft: install WSL', url: 'https://learn.microsoft.com/en-us/windows/wsl/install' },
  { title: 'uv: environments', url: 'https://docs.astral.sh/uv/pip/environments/' },
  { title: 'Colab: questions and answers', url: 'https://research.google.com/colaboratory/faq.html' },
] as const;

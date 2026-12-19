# Forge Neo Toolkit

Create a grid from the current **txt2img** or **img2img** gallery whenever you want one. Automatic grid creation can stay off.

1. Generate at least two images in one run.
2. Click **▦** next to Save ZIP below the preview. The grid opens in the gallery and the individual images remain available.
3. Click **💾 Save** with the grid selected. Enable **When using the "Save" button, only save the selected image** if you want just the grid. You can also download the preview directly.

The button uses Forge Neo’s grid layout, background and batch size. It skips existing native grids and replaces its own previous grid. It uses the first individual image’s generation information. The toolbar Save action keeps the manual save directory and uses Forge Neo’s automatic grid naming and file format settings. Numbered grids use the `grid-0000` sequence in that directory. With extended grid filenames enabled, Forge applies your configured filename pattern.

The preview download button and **Save image as** use the grid filename and format at preview time. Numbering uses the next available grid number in the toolbar Save directory. Creating the preview only writes temporary files. Browser downloads to a different folder do not advance Forge’s counter, and the browser may add a suffix for duplicate names. A later toolbar Save uses the date and time of that save.

## Installation

In Forge Neo, open **Extensions → Install from URL**, paste the following URL and click **Install**.

```text
https://github.com/a-l-e-x-d-s-9/forge-neo-toolkit.git
```

Alternatively, run this command from the Forge Neo root directory.

```sh
git clone https://github.com/a-l-e-x-d-s-9/forge-neo-toolkit.git extensions/forge-neo-toolkit
```

Restart Forge Neo after installation. No additional packages or core edits are required. To disable the extension, use the Extensions tab and restart.

## Compatibility and testing

Tested with Forge Neo `7d6fd36c` and Gradio 4.40.0. Run the component tests with Forge Neo’s Python from this directory using `python -m unittest discover -s tests`.

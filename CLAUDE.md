# Instructions for this directory

## Keep `notebook_readme.md` up to date

`notebook_readme.md` documents the notebooks in this directory so that a later notebook, written by a person or an agent, can use their output files without reading the notebooks. Whenever you create or change a notebook (`.ipynb`) in this directory, update `notebook_readme.md` in the same task, before you finish:

- If the notebook has no section yet, add one, following the structure of the existing sections:
  - **Summary:** what the notebook does and its main steps.
  - **Input files:** what it reads and the format details needed to use them.
  - **Output files:** every file it writes, with names, columns or keys, units and conventions, in enough detail to load and use them without opening the notebook.
  - **Caveats:** any for people using the outputs.
- If it has a section, revise every part your change affects: methods, settings, inputs, output names or columns, and caveats. Remove anything that is no longer true.
- Keep the readme general. Don't record counts or results from one run, such as the number of rows, which dates were dropped or correlation values. Say instead that such things can vary, for example that rows may have been dropped.
- Read the current readme before editing it, since the user may have changed it.
- Tell the user, briefly, what you changed in the readme.

## Keep `README.txt` up to date

`README.txt` lists files in this directory, each with a description of 2-3 lines at most. Whenever you create, change, rename or delete a file in this directory, or work on one that isn't listed yet, update `README.txt` in the same task, before you finish:

- Add an entry for any file you work on that isn't listed, and revise or remove entries your change makes wrong.
- Keep it plain text, with no Markdown or other formatting, in the same format as the existing entries: the file name on one line, then its description.
- The user edits this file by hand and adds files to it. Read it before editing, and keep their entries and wording unless your change makes them wrong.
- Tell the user, briefly, what you changed in it.

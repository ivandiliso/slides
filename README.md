# Teaching Slides 

Slides and hands-on material for my lectures at the Department of Computer Science, University of Bari Aldo Moro, developed within the [KLEIS](https://kleis-uniba.github.io) lab.

All decks are written in Markdown with [Marp](https://marp.app) and styled with a custom theme (`themes/navis.css`). A ready-to-read PDF is included for each lecture.


## Lectures

| # | Topic | Slides | Source | Extras |
|---|-------|--------|--------|--------|
| 1 | Introduction to Knowledge Graph Embeddings | [PDF](source/Introduction_KGE/main.pdf) | [Markdown](source/Introduction_KGE/main.md) | — |
| 2 | Hands-on with PyKEEN | [PDF](source/Introduction_PyKEEN/main.pdf) | [Markdown](source/Introduction_PyKEEN/main.md) | [Notebook](source/Introduction_PyKEEN/notebook.ipynb) |
| 3 | Graph Neural Networks and Relational GNNs | [PDF](source/GNN_and_RGNN/main.pdf) | [Markdown](source/GNN_and_RGNN/main.md) | — |




## Building the slides


1. Install the [Marp for VS Code](https://marketplace.visualstudio.com/items?itemName=marp-team.marp-vscode) extension.
2. Open the **repository root** in VS Code and register the theme in `.vscode/settings.json`:

   ```json
   {
     "markdown.marp.themes": ["./themes/navis.css"]
   }
   ```

3. Open any `main.md` and use the Marp preview, or **Marp: Export Slide Deck** to produce a PDF.




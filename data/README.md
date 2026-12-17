# Data

The raw data are **not** part of this repository. Both datasets are public on Mendeley Data under CC BY 4.0.

> **Warning.** The HTML files are copies of live phishing pages. Treat them as text only: do not open them in a
> browser, do not render them and do not follow the links inside them. The notebooks read them as plain text.

## Dataset A: CompPhish (version 4, 2024-25)

Download: <https://data.mendeley.com/datasets/fmbs4kp9wz/4> (DOI 10.17632/fmbs4kp9wz.4)

Expected layout (any parent folder name works; the notebooks search for these files):

```
data/CompPhish/
    mapping.csv                 # serial_number, url, label, html_available
    features.csv                # the released 70 features
    All_HTML/<serial>.txt       # raw HTML, one file per page
    feature_extractor_code/     # the dataset's feature extractor (imported by the notebooks)
    resources/                  # brand list and free-hosting list
```

## Dataset B: Phishing Websites Dataset (PWD, version 1, 2020-21)

Download: <https://data.mendeley.com/datasets/n96ncsr5g4/1> (DOI 10.17632/n96ncsr5g4.1)

```
data/PWD/
    index.sql                   # table index: rec_id, url, website (HTML file name), result (1 = phishing), created_date
    dataset-part-1/ ... dataset-part-8/   # the HTML files named in the website column
```

`index.sql` is parsed as text; it is never executed.

## On Kaggle

Upload both folders as Kaggle datasets and attach them to the notebook. The notebooks look under
`/kaggle/input/**` first and under the current folder otherwise.

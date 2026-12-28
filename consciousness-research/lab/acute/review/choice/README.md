# Search and decision checks, 28 December 2026

Run from `consciousness-research/lab/acute` with Python 3.10 or newer. The search is public metadata only.

    python review/choice/screen.py /tmp/lab-papers-28 > /tmp/lab-counts.tsv
    diff -u review/choice/snapshot.tsv /tmp/lab-counts.tsv
    python review/choice/bounds.py

The first 20 rows of the snapshot give the arXiv category and its October, November and December 2026 listing sizes respectively. The script checks the count on each monthly listing against distinct IDs before pooling. This includes the requested 30 October through 28 December window as available at search time, plus earlier October. Papers are indexed by listing month. An ID can arrive with an older submission date, and an old paper revised this month can fall outside the listings.

The remaining rows give deduplicated counts per source, then counts and SHA-256 digests of the descending ID lists for each topic. The script writes those lists to the external cache. The arXiv scan matches titles. The second scan matches titles and abstracts from Hugging Face Papers, up to 100 results per query in queries.txt across years. The indexes and topics overlap. Counts measure screening coverage only. I followed up plausible matches in the papers and their references, including work outside these lists. This is a priority check with incomplete recall. Rankings, revisions, late listings and API availability will change. Use an empty external directory for a new search.

The short arithmetic check enumerates the equally likely worlds for the echo question and the four error combinations for the review question. These are bounds on proposed designs. No model is run.

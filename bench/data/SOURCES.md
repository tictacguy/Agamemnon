# Evaluation text sources

`eval_text.txt` is the fixed text used by `aga-run --score` for quality comparisons.
It is three parts, joined by a blank line, and must not be edited: results are
only comparable on the exact same bytes.

1. Charles Darwin, *On the Origin of Species* (1859), Introduction, from Project
   Gutenberg eBook #1228 (public domain in the USA), the 2,600 characters starting
   at "When on board H.M.S. ‘Beagle,’", cut at the last full stop.
2. Jane Austen, *Pride and Prejudice* (1813), Chapter 1, from Project Gutenberg
   eBook #1342 (public domain in the USA), the 2,600 characters starting at "It is
   a truth universally acknowledged", cut at the last full stop.
3. A short Python module (an LRU cache and a k-smallest helper) written for this
   project, released under the repository's MIT license.

Line endings are LF; the file is UTF-8.

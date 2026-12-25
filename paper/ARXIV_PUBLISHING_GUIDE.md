# Official arXiv Publishing, Authorship & Credit Guide

> **Target Venue:** [arXiv.org](https://arxiv.org/) — Primary Category **`cs.DS`** (*Data Structures and Algorithms*), Cross-List **`cs.PF`** (*Performance*)  
> **Manuscript Source:** [`paper/pextradix.tex`](./pextradix.tex) + [`paper/references.bib`](./references.bib)  
> **Code Artifact:** `https://github.com/Fazzbro/sorting-singularity` (Release `v4.0.0`, Apache-2.0)

This guide walks you step by step—from preparing your real author identity and credit lines, to compiling an arXiv-compliant `.tar.gz` bundle, getting your first-time **`cs.DS` endorsement**, passing arXiv moderation, and sharing your preprint professionally.

---

## Step 1: Set Up Proper Author Identity & Credit (Mandatory Before Uploading)

arXiv is a moderated scientific archive with strict authorship and transparency rules. Before compiling your final PDF, edit lines **76–82** and **468–476** of `paper/pextradix.tex`:

### 1.1 Real Author Name & Affiliation
arXiv **requires your real name** (not a pseudonym or GitHub username alone). Replace the placeholders in `paper/pextradix.tex`:
- `[Your Full Name]` $\to$ Your real academic/legal name (e.g., `First Last`)
- `[Department of Computer Science], [Your University]` $\to$ Your actual college/university and department (first-year undergraduate students are 100% allowed to list their university affiliation!)
- `[City, Country]` $\to$ Your university's city and country
- `[your.email@university.edu]` $\to$ Preferably your **`.edu` / official university email** (this also helps significantly with arXiv's endorsement & moderation trust checks!)
- `[0000-0000-0000-0000]` $\to$ Your free **[ORCID iD](https://orcid.org/register)** (takes 2 minutes to create; permanently links your publications across your entire career)

Also update `CITATION.cff` at the repo root with your real `family-names`, `given-names`, `affiliation`, and `orcid` so GitHub's *"Cite this repository"* button matches your arXiv paper identically.

### 1.2 Authorship Credit & arXiv's Official Policy on Generative AI Tools
- **Human Authorship Only:** Under arXiv's official authorship policy, **generative AI tools cannot be listed as co-authors** because AI tools cannot take legal or scientific responsibility for a paper.
- **Full Scientific Responsibility:** By submitting as sole author (or lead author with any human collaborators/advisors who contributed significantly), you affirm that **you understand, verified, and stand behind every theorem, proof, line of code, and benchmark number** in the paper.
- **Transparent Acknowledgment (Best Practice):** We already included a clean, academic *Acknowledgments and Transparency Statement* in Section 9 of `paper/pextradix.tex` crediting:
  1. The open-source SOTA authors whose libraries were benchmarked (Google Highway, Intel `x86-simd-sort`, `IPS⁴o`, `ska_sort`),
  2. Any human mentors, professors, or peers who review your draft before submission (add their names with their permission!), and
  3. Transparent disclosure that AI coding/writing assistants were used as engineering productivity tools under your direction while you bear full scientific responsibility.

> **Tip for First-Year Students:** Ask a Data Structures & Algorithms (DSA) or Computer Architecture professor at your university to read your draft PDF before you submit. Not only will they give priceless feedback—they can often become your **arXiv endorser** (Step 4)!

---

## Step 2: Compile the Manuscript & Generate `.bbl` (Overleaf or Local TeX Live)

arXiv does **not** run `bibtex` on your `.bib` file for you—it compiles your `.tex` file directly and expects the pre-generated **`.bbl`** file alongside your `.tex` file.

### Option A: Overleaf (Easiest — Zero Local Install, Free)
1. Go to [overleaf.com](https://www.overleaf.com/) and create a new blank project named `PextRadix-arXiv`.
2. Upload **`paper/pextradix.tex`** and **`paper/references.bib`**.
3. Click **Recompile** (Compiler: `pdfLaTeX`, TeX Live 2023/2024/2025). Verify there are **0 errors** and inspect every page, figure, and table visually.
4. Click **Submit** $\to$ **arXiv** (or click **Logs and output files** $\to$ **Other logs & files** $\to$ download `output.bbl` and rename it to **`pextradix.bbl`**).

### Option B: Local TeX Live / MiKTeX (Command Line)
If you install [TeX Live](https://tug.org/texlive/) or [MiKTeX](https://miktex.org/) on Windows/Linux:
```bash
cd paper
pdflatex pextradix.tex
bibtex pextradix
pdflatex pextradix.tex
pdflatex pextradix.tex
```
Verify:
- `0` LaTeX errors
- `0` undefined citations (`[?]`) or undefined references (`??`)
- `pextradix.bbl` was generated cleanly in `paper/`.

---

## Step 3: Package the Official arXiv Source Bundle

Create a clean folder (e.g., `arxiv_upload/`) containing **ONLY** these exact files:
- `pextradix.tex` (with your real name/affiliation filled in)
- `pextradix.bbl` (compiled from `references.bib` in Step 2)

> **Important:** Do **NOT** include `pextradix.pdf`, `.aux`, `.log`, `.out`, `.blg`, or `.synctex.gz` in the upload bundle. Because our figures (Figure 1 architecture diagram and Figure 2 speedup chart) are pure vector **TikZ / PGFPlots** inside `pextradix.tex`, you do not even need external PNG/PDF figure files—arXiv's TeX Live renders crisp publication-grade vector graphics automatically!

Compress `pextradix.tex` and `pextradix.bbl` into `pextradix_arxiv_v1.tar.gz` (or upload the two files directly in arXiv's upload UI).

---

## Step 4: Create Your arXiv Account & Obtain First-Time `cs.DS` Endorsement

1. Register at [arxiv.org/user/register](https://arxiv.org/user/register) using your **university `.edu` / institutional email** if you have one, and link your **ORCID**.
2. Start a new submission and choose:
   - **Primary Category:** `cs.DS` — *Data Structures and Algorithms*
   - **Cross-List Category (optional, recommended):** `cs.PF` — *Performance*
3. Because this is your first submission in `cs.DS`, arXiv will show an **Endorsement Required** page with a **6-character endorsement code** (e.g., `ABC123`) and an endorsement URL.

### How to Get Endorsed as a 1st-Year Student (Zero Stress!)
An endorser for `cs.DS` is simply any researcher who has authored papers in `cs.DS` on arXiv (typically a CS professor at your university, or an active algorithms/systems researcher). **Best order to reach out:**
1. **Your own university's CS faculty** (Algorithms / Data Structures / Systems / HPC professors — search Google Scholar or `arxiv.org` for `author:"Professor Name" cs.DS`).
2. **An algorithms / systems researcher** whose work relates closely to sorting/SIMD (only after polishing your PDF completely!).

#### Ready-to-Send Polite Endorsement Email Template
> **Subject:** Request for arXiv `cs.DS` Endorsement — Undergraduate Research Preprint on BMI2/SIMD Sorting (*PextRadix*)
>
> Dear Professor [Last Name],
>
> I am a first-year undergraduate student in [Department] at [Your University]. Over the past semester, I have been working on an algorithm engineering research project on high-throughput in-memory sorting for scattered-entropy 64-bit keys (such as 3D Morton Z-order codes, composite SQL keys, and Snowflake IDs) using x86-64 BMI2 `PEXT`/`PDEP` and register-resident AVX-512/AVX2 partitioning.
>
> I have prepared a complete preprint manuscript (*"PextRadix and Singularity-VQ: Hardware-Compressed Active-Bit Radix and Register-Resident Vectorized Sorting in Strictly $O(1)$ Space"*) along with an open-source Apache-2.0 C++20 repository, formal correctness proofs, ASan/UBSan/TSan CI verification, and reproducible 15-seed benchmarks against Google Highway `VQSort`, Intel `x86-simd-sort`, `IPS⁴o`, and `ska_sort` across five x86-64 server microarchitectures.
>
> - **Preprint PDF:** [Attach PDF directly or link Google Drive / Overleaf read-only link]
> - **GitHub Repository (`v4.0.0`):** `https://github.com/Fazzbro/sorting-singularity`
>
> As this is my first submission to arXiv `cs.DS`, I need an endorsement from an established `cs.DS` author. If you find the work appropriate for `cs.DS`, I would be deeply grateful if you could endorse my submission using arXiv code **`[YOUR-6-CHAR-CODE]`** at `https://arxiv.org/auth/endorse?x=[YOUR-6-CHAR-CODE]`. I would also welcome any critical feedback or suggestions to improve the paper before submission.
>
> Thank you very much for your time and consideration.
>
> Best regards,  
> [Your Full Name]  
> B.S. / B.Tech Student, [Department], [Your University]  
> ORCID: [Your ORCID] | GitHub: `https://github.com/Fazzbro/sorting-singularity`

---

## Step 5: Complete the arXiv Submission Wizard

Once endorsed, complete the 5-screen submission flow:
1. **License:** Choose **CC BY 4.0** (*Creative Commons Attribution 4.0 International*) — strongly recommended for open CS research so others can cite, reuse figures, and build on your paper with attribution. (Alternatively, arXiv's default *non-exclusive license to distribute*.)
2. **Upload Files:** Upload `pextradix.tex` and `pextradix.bbl` (or your `.tar.gz`).
3. **Process & Preview PDF:** Click **Process Files** and **download and inspect every single page** of the PDF compiled by arXiv's server! Check margins, equations, TikZ Figure 1, PGFPlots Figure 2, tables, and the bibliography.
4. **Metadata Screen:**
   - **Title:** `PextRadix and Singularity-VQ: Hardware-Compressed Active-Bit Radix and Register-Resident Vectorized Sorting in Strictly O(1) Space` (plain text/LaTeX math, no newlines)
   - **Authors:** Your real full name (e.g., `First Last`)
   - **Abstract:** Paste the clean plain-text/LaTeX abstract from `pextradix.tex` (remove custom macros like `\vqsort{}` and `\pextradix{}` in the web form — write `VQSort`, `PextRadix`, `Singularity-VQ`, `x86-simd-sort`, `IPS4o`, `ska_sort`, `$O(1)$`, `$\Omega(n \log n)$` directly so arXiv's HTML abstract renders cleanly!)
   - **Comments:** `11 pages, 2 figures, 5 tables. Source code, pinned baselines, and CI logs at https://github.com/Fazzbro/sorting-singularity (v4.0.0, Apache-2.0).`
   - **ACM Class (optional):** `F.2.2; E.1; D.4.8`
5. **Final Submit & Moderation:** Click **Submit Article**. arXiv moderators review submissions in 1–2 business days (announcements publish daily at 20:00 US Eastern Time, Sunday–Thursday).

---

## Step 6: After Publication (Versioning, Citations & Peer-Reviewed Venues)

Once your paper receives an official identifier (e.g., **`arXiv:2612.XXXXX`**):
1. Add the arXiv badge and citation block to `README.md` and `CITATION.cff` in `sorting-singularity`.
2. Add your arXiv paper to **Google Scholar**, **ORCID**, **LinkedIn**, and your **resume/CV**.
3. **Updating (`v2`, `v3`):** If you later add bare-metal `perf stat` counters, ARM SVE2 `BEXT` ports, or faculty feedback, you can upload a revised `v2` under the exact same arXiv ID at any time.
4. **Optional Peer-Reviewed Next Steps:** After getting feedback on the arXiv preprint, strong peer-reviewed venues for algorithm engineering papers like this include:
   - **SIAM ALENEX** (*Symposium on Algorithm Engineering and Experiments*)
   - **SEA** (*Symposium on Experimental Algorithms*)
   - **ACM JEA** (*Journal of Experimental Algorithmics*)
   - **ESA** (*European Symposium on Algorithms — Engineering & Applications Track*)

---

## Pre-Submission Final Checklist

- [ ] Replaced `[Your Full Name]`, university, email, and ORCID in `paper/pextradix.tex` and `CITATION.cff`
- [ ] Reviewed every proof (Theorems 3.1–3.5) and confirmed you can explain each step fluently
- [ ] Compiled cleanly via Overleaf or `pdflatex` + `bibtex` with **0 errors** and **0 `[?]` / `??`**
- [ ] Visually inspected every page of the rendered PDF (especially Figure 1, Figure 2, and Tables 1–5)
- [ ] Removed custom LaTeX macros from the arXiv web-form Abstract field
- [ ] Packaged only `pextradix.tex` + `pextradix.bbl` (no `.pdf`/`.aux`/`.log`)
- [ ] Obtained `cs.DS` endorsement and chose license (`CC BY 4.0` recommended)

# Soybrary

Web scraper and gallery server for building your own local Soyjak library.

![Preview](preview%20soybrary.png)

## Quick start

### Windows

Install Python 3.10 or newer. From PowerShell in the project folder, run:

```powershell
.\setup.bat
.\start.bat
```

Setup creates a local Python environment and installs the dependencies and
Playwright Chromium. On subsequent launches, double-click `start.bat`.

### macOS and Linux

Install Python 3.10 or newer, then run from the project folder.

```bash
./setup.sh
./start.sh
```

Both launchers open the gallery in your default browser. The default address
is `http://127.0.0.1:8000`. Keep the terminal open while using the gallery
and press Ctrl+C to stop the server.

## Scraping

Use the gallery's **Scrape** button, or run the scraper directly. On Windows
use the local Python environment from PowerShell.

```powershell
.\.venv\Scripts\python.exe scraper.py --start 1000 --limit 500
```

On macOS and Linux, use the same environment with this command.

```bash
./.venv/bin/python scraper.py --start 1000 --limit 500
```

Both share one library, so a run started in the UI resumes where the CLI left
off. `ffmpeg`/`ffprobe` are optional — without them videos are validated by
signature only and get no thumbnails.

If Soybooru requests browser verification, the scraper opens a visible Chromium
window. Complete the site's verification there and leave the window open while
the scrape runs. If verification cannot be completed within two minutes, or the
site continues to deny API access, the scrape stops with an error. Previously
failed posts can be retried by starting a scrape from their IDs.
If 30 posts in a row fail or return empty, the scraper pauses the run. The
gallery asks whether to retry the remaining range; the CLI asks the same
question in the terminal.

Settings live in `config.json`: `concurrency`, `delay_ms`, `data_dir`,
`validate_images`/`validate_videos`, `sanitize_images`/`sanitize_videos`,
`pregenerate_thumbnails`, `thumbnail_size`, `host`/`port`. The scrape endpoints
are unauthenticated, so only widen `host` on a network you trust.

## Library

`data/` holds `images/`, `videos/`, `thumbnails/`, `metadata/` and
`soybooru.db` (catalog, search index, scrape state). Deleting the database
loses scrape progress; `thumbnails/` regenerates on demand.

Search accepts complete tags and file extensions such as `mp4` or `webm`.
Enter a numeric post ID directly, or use `id:567`. Uploaders can be searched
by name or with `uploader:alice` and `uploader:"Alice Smith"`. Multiple
terms are combined with AND. Use `variant:` and `subvariant:` to restrict
those fields. Search results require complete values, while the suggestion
list offers completions as you type.

File extensions are added to tags when scraping. Existing catalog entries
receive extension tags and an exact-value search index automatically when
the database is opened.

Built for a few hundred thousand posts: indexed listing and search, WAL so
browsing stays responsive during a scrape, media resolved by post id with
immutable cache headers, and animations fetched only as they approach the
viewport.

## Tests

Run the test suite using the local Python environment.

```powershell
.\.venv\Scripts\python.exe -m unittest discover
```

```bash
./.venv/bin/python -m unittest discover
```

## Related

An SDXL LoRA trained on a Soybrary library is available on
[Hugging Face](https://huggingface.co/ChineseWhiteGuy/soy_diffusion).

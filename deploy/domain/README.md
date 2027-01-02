# ScentLens on Vercel

[Watch two scans at scentlens.bhanusadhu.com](https://scentlens.bhanusadhu.com/). The public page plays a recording while live scans are paused.

## What ships

The Vercel project `scentlens` deploys this directory from GitHub on pushes to `main`. It serves static files with no build step. [vercel.json](vercel.json) sends the home page to [paused.html](paused.html). No request on the page loads the model or submits a photo.

- [The recording](demo.mp4) shows a match and a conflicting label. The [poster](demo-poster.png) works with reduced motion and [the GIF](demo.gif) also appears on GitHub.
- [The social preview](og.png) comes from [the card template](../brand/og-source.html). Keep it in sync with [the scanner preview](../brand/og.png).
- [robots.txt](robots.txt) blocks bulk crawlers, query strings and Gradio API paths. Keep Vercel's AI Crawlers setting on Deny.

## Check a release

1. Open `paused.html` locally. Test the video, keyboard controls and Results link at phone and desktop widths.
2. Check that the production deployment matches the latest commit on `main`. Visit the domain and verify that the video, preview and robots file load.
3. Keep the recording available while the Modal workspace is disabled. [The deploy workflow](../../.github/workflows/deploy.yml) publishes the scanner separately. A successful build alone cannot confirm that inference works.

## When live scans are available

First verify that the [Modal service](../modal_app.py) can complete a sample scan with the correct upload limit, label reader and model export. Only then change the Vercel rewrite to proxy the scanner. Keep local assets and crawler rules available. Check uploads, results and the API through the public address. To pause again, copy [vercel.paused.json](vercel.paused.json) over `vercel.json` and deploy.

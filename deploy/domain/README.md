# scentlens.bhanusadhu.com

A Vercel project with no build. The project `scentlens` is connected to this repository with
its Root Directory set to `deploy/domain`, so every push to `main` redeploys it; with the
root left at `.`, a push would deploy the whole repository and the domain would 404.

## Right now: the live demo

`vercel.json` rewrites every path to the Modal demo (`deploy/modal_app.py`), so the address
stays on the domain. Vercel serves a matching static file before it applies a rewrite, which
is why `robots.txt` still comes from this folder and why the status page is not called
`index.html` (it would shadow the demo at `/`).

## Pausing the live demo

When the free Modal credit runs out, show the status page and the recorded demo
(`demo.gif`) instead of the raw hosting error:

```sh
cp vercel.paused.json vercel.json
git add vercel.json && git commit -m "deploy: pause the live demo" && git push
```

`vercel.paused.json` serves `paused.html` at `/`. To go live again, put the Modal rewrite back
in `vercel.json` (see git history) once a hosted scan succeeds.

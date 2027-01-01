# RescueVision dashboard (replay)

An in-car style screen that replays a RescueVision pipeline run: front and in-cabin feeds, crash and injury flags, a 10-second alarm countdown with **Cancel**, the simulated emergency alert, and a timeline of what the models saw.

It's a static site (HTML/CSS/JS, no build step, no external requests). The models run beforehand in `rescuevision_pipeline_colab.ipynb`; the dashboard only plays back their output.

## Add data

1. Run `rescuevision_pipeline_colab.ipynb`. Its last step saves `rescuevision_dashboard_data.zip` to your Drive.
2. Unzip it into `dashboard/data/` so you have `dashboard/data/demos.json` and one folder per clip (`timeline.json`, `front.mp4`, `cabin.mp4`, snapshots).

## Run locally

Browsers block `fetch` from `file://`, so serve the folder:

```
cd dashboard
python -m http.server 8000
```

Then open http://localhost:8000.

## Host it

Drag the `dashboard` folder (with `data/`) into Netlify Drop, or point any static host at it.

## What's real and what's simulated

- **Real:** detections, timings, blood coverage and eyes-closed / head-slumped states all come from the models via `timeline.json`.
- **Simulated:** the rear camera, GPS map, and the "alert sent" actions (the pipeline writes `alert.json`; it doesn't contact anyone).

## Demo data in this repo

`data/` holds three replayed runs. The dashcam clips come from the Roboflow Universe "Accident Detection Model" dataset (CC BY 4.0). The in-cabin clip is built from the repo's `images and videos/bleeding in accident.jpeg` example.

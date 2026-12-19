# sightline

Search security footage by describing what someone wore or carried, then see where they went. It does not use face recognition.

![Search page](docs/search.png)

It also lists events for a person to review:

- **Restricted area:** someone entered a zone you marked as off limits.
- **Long stay:** someone stayed in a zone past a time limit.
- **Carried item:** someone is holding an item on your alert list.
- **Item changed:** a shelf or table looks different after someone's visit, for example because an item is gone.

## Results

Measured with `scripts/evaluate.py` on four real clips showing 25 people. One clip was used for tuning, and the tracker's rule for people leaving the frame came from a mistake found in another, so treat these as small-sample results.

| Test | Result |
| --- | --- |
| Tracks created for 25 people | 28 (one person, often hidden behind another, was split into 4) |
| Main clothing colour correct | 41 of 50 (82%) |
| Item removed from a table, 20 px or larger | right person flagged in 12 of 12 staged trials |
| Item removed, 10 px | missed in all 6 trials |
| Nothing removed | 0 false alarms in 6 visits |
| Detector speed on 2 CPU cores | 9 frames/s |

For the staged trials, a box is drawn onto real footage and disappears during one person's visit. Clothing labels are in `scripts/labels.json` and were judged by eye.

## Run it

```sh
pip install -e .
python -m sightline run video.mp4 --config configs/store.json --out out
python -m sightline find out "teal shirt and black pants"
python -m sightline serve out   # http://localhost:8002
```

The first run downloads the detector (36 MB). Zones and watched spots are set in a JSON file, as fractions of the frame. See `configs/store.json`.

## How it works

1. **Detect:** YOLOX-s finds people and a few carried items in each frame.
2. **Track:** a Kalman filter predicts each person's position, and Hungarian matching pairs predictions with detections. Weak detections keep a track alive while someone is partly hidden.
3. **Describe:** pixels from the torso and legs are sorted into 12 named colours and averaged over the whole track.
4. **Relink:** someone who disappears mid-scene gets the same ID back if their clothing and position fit. Someone who left the frame needs a closer match, because the next person in may be someone else.
5. **Watch:** each watched spot is compared before and after every visit, ignoring overall changes in light.

## Privacy and responsible use

- **No faces:** there is no face recognition, and heads are blurred in every saved image. The blur covers the top of each detected person, so someone the detector misses is not blurred.
- **Clothing and items only:** words such as "tall", "young" or "man" are not used, and the search says so.
- **No suspicion score:** events say what was visible, not what someone meant to do. A person should check the footage before anyone acts.
- **Before using it on real people,** check your local rules on video surveillance, put up notices, and delete results you no longer need.

## Limits

- Two people dressed alike can't be told apart by description.
- It covers one fixed camera at a time.
- Carried items are unreliable when people are small in the frame. The detector knows backpacks, handbags, suitcases, umbrellas, knives, scissors and baseball bats. It does not know crowbars or other tools, which would need a model trained on labelled images of them.
- An "item changed" event can also mean something was moved or added.

## Develop

```sh
pip install -e ".[dev]"
pytest
PYTHONPATH=. python scripts/evaluate.py   # downloads 31 MB of clips
```

## Credits

- Detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache 2.0.
- Test clips and screenshot footage: [Intel sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0.

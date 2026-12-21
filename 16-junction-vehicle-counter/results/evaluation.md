# Junction counter evaluation

Two held-out 3-minute clips (seeds 2 and 3: different camera pose, sun angle, traffic and vehicles from
the training clip). A count is correct when a real vehicle crossed the same exit line within 2.5 s;
counts and ground truth are matched one-to-one.

| Configuration | Clip | Counted / true | Count precision | Count recall | Count F1 | Class accuracy | Speed error (MAE) |
|---|---|---|---|---|---|---|---|
| Full pipeline (CNN classes) | seed2 | 126 / 125 | 81.7% | 82.4% | 82.1% | 90.3% | 4.0 km/h |
| Full pipeline (CNN classes) | seed3 | 125 / 127 | 85.6% | 84.3% | 84.9% | 86.0% | 5.0 km/h |
| Size-only classes (random forest on metres) | seed2 | 126 / 125 | 81.7% | 82.4% | 82.1% | 86.4% | 4.0 km/h |

Class accuracy is measured on the correctly matched counts. The size-only row uses the same detector and
tracker, so only the class column changes.

Vehicle CNN: 8,688 crops from 143 vehicles in the training clip; 96.4 % accuracy on crops of vehicles held out
from training (models/vehicle_cnn.json).

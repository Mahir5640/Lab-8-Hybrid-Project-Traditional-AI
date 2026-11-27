# Lab 8 — Hybrid Project: Traditional + AI

**Mahir Foysol Chowdhury**  
Mathematical Algorithms (DSP) — Image Processing Labs

## 1. Input image and goal

I used MATLAB's `peppers.png` sample image. The goal was to see how
color segmentation changes SqueezeNet's classification of a scene
containing several peppers. To run the experiment, open
`lab8_hybrid_classification.m` and click Run.

![Original peppers image](screenshots/01-original.png)

## 2. Traditional preprocessing with k-means

I converted the RGB image to CIELAB and grouped the pixels into two
clusters using the a* and b* color channels. I selected the cluster
with the higher average a* value because higher a* indicates a shift
toward red. The mask kept pixels from that cluster and set all other
pixels to black.

The mask selects pixels by color, so it can keep parts of several
peppers and remove parts of the target that belong to the other cluster.

![K-means mask and masked image](screenshots/02-segmentation.png)

## 3. Classification with pretrained SqueezeNet

I resized both the original RGB image and the masked RGB image to
the size required by SqueezeNet. I ran both images through the same
pretrained network and recorded the highest-scoring label for each.
The original image provides the AI-only baseline. The masked image
provides the hybrid result.

![SqueezeNet inputs and predictions for both pipelines](screenshots/03-classification-comparison.png)

## 4. Results and limitations

| Pipeline | Top prediction | Model confidence |
| --- | --- | ---: |
| AI only | [copy original label] | [copy confidence]% |
| K-means + AI | [copy hybrid label] | [copy confidence]% |

[Measured results](lab8_results.csv)

**Observation:** [Say whether the top label changed. Explain which
prediction better describes the peppers and identify one visible
detail that the mask preserved or removed.]

A more appropriate top label would support using the hybrid pipeline
for this example. A higher confidence score alone cannot establish
an accuracy gain, especially when the predicted class changes.
This test uses one image. The blacked-out areas may remove distracting
colors, but they can also remove context or parts of the peppers.
Testing several labeled images would show how often segmentation
helps or hurts classification.

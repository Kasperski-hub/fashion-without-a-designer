# Model Card — Fashion style recommender (v1 baseline, v2 reweighed)

**Owner:** RK2 project, variant 7 · **Date:** December 2026 · **Code:** `api/main.py`, `src/fashionlab/build_api_model.py`

## What it does
Given one 28×28 grayscale product photo, the service returns its **category** (10 classes), a **style group**
(one of 3 shape clusters from Stage 1: upper-body garments / footwear / long narrow items) and the **5 most similar items**
in a 5 000-item catalogue (cosine similarity of a CNN embedding). Intended use: browsing aid and "similar items" widget
for a shop catalogue that uses centred studio product photos. **Not intended** for photos of people, user-uploaded street
photos, colour images, pricing, or any decision about a person.

## Model
Small CNN (2 conv + 1 dense layer, 128-d embedding), trained 4 epochs, Adam, seed 0, on the 60 000 Fashion-MNIST training
images. v2 is identical but weights each training image by p(style | category)^-1.5 (Stage 3 mitigation).

## Data
Fashion-MNIST (Zalando, MIT licence): 70 000 grayscale product images, 10 categories, 7 000 each. Public, contains no people.

## Performance (test set, 10 000 images)
| | v1 | v2 (reweighed) |
|---|---|---|
| Accuracy | 0.905 | 0.904 |
| Majority − minority-style recall gap (Stage 3, 5 seeds, 30 k training subset) | 0.078 ± 0.020 | 0.024 at α = 1.5 |

Stage 3 classifier (5 seeds) shows: accuracy 0.892 ± 0.003; **Shirt 0.70** vs Bag 0.98 recall; minority-style recall 5.5
points lower (95 % CI 3.9–7.2); dark garments 2.6 points lower (CI 1.1–4.1); worst subgroup **Shirt × minority style 0.44**
(CI 0.37–0.51, n = 227).

## Known limitations and who could be harmed
* **Missing categories and people:** no skirts, shorts, hats, scarves, jewellery, kids' or plus-size clothing, traditional or
  religious dress. Such items will be forced into one of 10 classes with possibly high confidence. Small sellers of these
  goods would get wrong recommendations and less visibility.
* **Minority styles are under-served:** less common cuts of shirts and coats are recognised worse and appear less often
  in recommendations; the generator (Stage 2) produces them 12 % less often than they occur — feedback loops can make them rarer.
* **Proxy:** garment "ink coverage" alone predicts minority style (AUC 0.81); fairness cannot be achieved by dropping labels.
* **Distribution shift:** 90° rotated (flat-lay) photos drop accuracy to 0.09. A taxonomy change (concept drift) is invisible
  to the drift monitor (PSI 0.02) and needs labelled feedback.
* **Shirt vs T-shirt/Pullover/Coat** confusions dominate errors.

## Monitoring and rollback
PSI and KS on brightness, ink, aspect, texture, confidence and predicted-class mix per window of 1 000 requests
(alert PSI > 0.2). Weekly labelled sample for accuracy and minority-style recall. Rollback = restart with the previous
`MODEL_VERSION` (README, "Rollback plan").

## Ethical considerations
The model does not process personal data. The main risk is commercial and cultural: the catalogue's view of "fashion" is
narrow, Western and studio-shot, and the system will make that view look objective. Generated designs (Stage 2) recombine
training images and should not be presented as original designer work; copyright of the training images stays with their owners.

## Would I sign it?
Yes for the intended use (similar-item suggestions on centred studio photos, v2), with the "low_confidence" flag shown to
users and the monitoring above. No for any use outside the 10 categories or on photos of people.

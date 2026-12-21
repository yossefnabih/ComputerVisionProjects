# Leaf-disease classifier evaluation

6 tomato classes (PlantVillage), 6542 training / 1405 test images. **Field test** = the same
test leaves cut out and pasted onto unseen cluttered backgrounds (soil, grass, mulch, stones) with uneven
light and blur, so the model must recognise the disease, not the lab background.

| Model | Lab test: accuracy | Lab test: macro-F1 | Field test: accuracy | Field test: macro-F1 |
|---|---|---|---|---|
| kNN (k=5) | 95.4% | 0.949 | 19.1% | 0.109 |
| SVM (RBF) | 97.4% | 0.972 | 20.4% | 0.066 |
| CNN, standard augmentation | 97.4% | 0.969 | 26.9% | 0.165 |
| CNN + background-swap augmentation | 95.3% | 0.947 | 79.2% | 0.784 |

Per-class F1, CNN + background-swap augmentation:

| Class | Lab test | Field test |
|---|---|---|
| healthy | 0.988 | 0.848 |
| bacterial spot | 0.975 | 0.874 |
| early blight | 0.878 | 0.679 |
| late blight | 0.952 | 0.763 |
| leaf mold | 0.950 | 0.805 |
| septoria leaf spot | 0.939 | 0.733 |

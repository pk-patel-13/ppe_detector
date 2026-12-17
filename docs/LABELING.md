# Labeling rules

These rules apply to every own frame: train, val and the frozen test set. Labels are YOLO detect
format, one `class cx cy w h` row per box, normalised to 0-1.

## Classes

| Id | Class | Draw a box around |
|---|---|---|
| 0 | `person` | The whole visible body of each person, head to feet, including the gear they wear |
| 1 | `helmet` | Every hard hat, **worn or not** (on a head, in a hand, on a table) |
| 2 | `vest` | Every high-visibility vest, **worn or not** (on a body, carried, on a chair) |

The model only says what is present. Whether a person is compliant is decided later in
`rules.py` from where the helmet and vest sit relative to the person box. So a helmet in a hand
is still labeled `helmet`.

## Rules

1. **Tight boxes.** The box touches the visible edges of the object, with no margin.
2. **Visible part only.** Do not extend a box to where you guess the hidden part is.
3. **The 50% rule.** A partly visible item (cut by the frame edge or hidden behind something)
   gets a box only if at least 50% of it shows. When in doubt, apply this rule.
4. **Every instance.** Label all people, helmets and vests in the frame, including small ones
   in the background, as long as rule 3 holds.
5. **A worn vest** is boxed around the vest only, not the whole torso and not the arms.
6. **A worn helmet** is boxed around the helmet only, not the face.

## Not labeled (hard negatives)

These get **no** box. The frame is still kept, so the model learns they are not gear:

- a cap, beanie, hood or bike helmet (not a hard hat);
- yellow or orange clothes that are not a high-visibility vest (T-shirt, hoodie, rain jacket);
- people on a screen, poster or photo;
- reflections in a window or mirror.

A frame with no people and no gear keeps an **empty** label file.

## Train and val frames: pre-label, then correct

1. `python src/prelabel.py --weights <best.pt>` writes the model's boxes.
2. Correct every frame by hand: fix loose boxes, delete wrong ones, add missed ones.
   A pre-label is a suggestion; the rules above decide.

## Frozen test set: by hand, no pre-labels

`data/test_own/` is labeled from scratch with the same rules. `prelabel.py` refuses that folder.
Model suggestions would pull the test labels toward the model's own mistakes.

## QA

After labeling, re-check 10% of the frames (chosen at random with a fixed seed) against these
rules. Record the number of frames checked and the number of boxes added, deleted or moved in
`reports/phase_2.md`. If more than about 5% of the checked boxes change, re-check everything.

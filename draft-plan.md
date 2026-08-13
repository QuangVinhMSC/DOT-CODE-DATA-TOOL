Dot Code Synthetic Data Generator

The objective is to develop a synthetic data generation tool for dot codes, where letters, numbers, and symbols are represented by circular dots.

The initial character set includes:

Digits: 0–9
Lowercase letters: a–z
Uppercase letters: A–Z
Symbols: : and -
Additional characters can be added later.

Each character is defined using an m × n matrix. The matrix dimensions do not have to be identical for every character.

Each matrix element represents a possible dot position:

ON: the dot exists.
OFF: the dot does not exist.
Tab 1 — Character / Dot Matrix Editor

This tab is used to build the character template library.

The user should be able to:

Select the character being defined.
Configure its m × n matrix dimensions.
Click individual cells to toggle them ON/OFF.
Define the nominal dot size.
Define a random dot-size range:
Dot Size Min
Dot Size Max
Configure the nominal distance between dots.
Configure a random variation range for dot spacing.
Preview randomized versions of the character.
Save the character template into the library.

For example, A may use a 5 × 7 matrix, whereas - may only require a 5 × 1 matrix.

The logical dot matrix should be stored separately from the rendering parameters. This allows a single character definition to generate a large number of visual variations.

Tab 2 — Code Layout & Defect Generator

This tab defines the rules used to generate a complete code.

A code may contain one or multiple lines.

For example:

ABC-12345
12:35

The user should be able to configure:

Which characters may appear in each position.
Fixed or randomly selected characters.
Character spacing.
Random variation in character spacing.
Distance between lines.
Random variation in line spacing.
Optional text alignment rules.

The tab should also simulate realistic dot-printing defects.

Missing Dots

The user can configure:

the number of dots that may disappear;
or the percentage of missing dots.

The missing dots are randomly selected after the code has been generated.

Abnormal Dot Size

Some dots may be deliberately generated outside their normal random size range.

Examples include:

oversized dots;
undersized dots.

Parameters may include:

number of abnormal dots;
percentage of abnormal dots;
enlargement factor;
reduction factor.

This can simulate real printing defects such as weak nozzles, blocked nozzles, ink bleeding, or unstable droplet sizes.

Annotation Generation

When a code is generated, its AI annotations should be generated at the same time.

At minimum, the system should store:

character class;
character bounding box;
complete code bounding box;
optionally, bounding boxes for individual text lines.

It would be better to internally represent each character using a four-point polygon:

P1, P2, P3, P4

rather than relying exclusively on:

x_min, y_min, x_max, y_max

After rotation, shear, or perspective transformation, a polygon can still accurately represent the transformed character.

The final bounding box can then be recalculated from the transformed polygon.

Annotations can later be exported to formats such as:

YOLO Detection
COCO JSON
Pascal VOC

A preferred architecture is to maintain a dedicated internal annotation format and convert it into the required training format during export.

Tab 3 — Data Augmentation & Transformation

This tab generates additional variations of the synthetic dot codes in order to reproduce real production conditions.

The augmentations can be divided into two categories.

Geometric Transformations

Transformations that can be represented by affine or homography matrices include:

Translation
Rotation
Scaling
Non-uniform X/Y scaling
Shearing
Perspective transformation
Flipping, where applicable

Using homogeneous coordinates:

P
′
=HP

where:

P is the original point;
H is the transformation matrix;
P' is the transformed point.

The same transformation should be applied to:

the rendered dot code;
every character polygon;
the complete code polygon.

This keeps the generated labels geometrically consistent with the generated image.

After transformation, an axis-aligned bounding box can be recalculated from the transformed polygon.

Non-Geometric Augmentation

Other augmentations can be applied without necessarily modifying the bounding boxes:

Gaussian blur
Motion blur
Defocus blur
Image noise
Brightness adjustment
Contrast adjustment
Gamma variation
Exposure variation
Shadows
Uneven illumination
Color variation
JPEG compression
Sensor noise
Morphological dilation
Morphological erosion
Dot bleeding
Dot fragmentation

Additional local deformations may include:

curved text;
waviness;
elastic deformation;
local displacement.

These transformations cannot always be represented by one affine matrix. In such cases, the annotation polygons should be transformed using the same deformation field, after which the final bounding boxes can be recalculated.

Background Composition

After the dot code has been generated and augmented, it should be composited onto a realistic background.

Possible backgrounds include:

paper packaging;
cartons;
plastics;
metal surfaces;
curved surfaces;
real images collected directly from the production line.

The following properties can also be randomized:

code position;
size;
rotation;
perspective;
opacity;
blending;
contrast between ink and background.

A completed synthetic sample may consist of:

000001.jpg
000001.json

The annotation file may contain:

image
code_text
character_annotations
line_annotations
code_annotation
transform_history
generation_parameters

An export module can then convert these annotations into YOLO, COCO, VOC, or OCR-specific dataset formats.

Overall Pipeline
Character Definition
       ↓
Dot Rendering
       ↓
Code Layout
       ↓
Dot Defect Simulation
       ↓
Generate Character Polygons
       ↓
Geometric Transformation
       ↓
Update Polygons / Bounding Boxes
       ↓
Image Augmentation
       ↓
Background Composition
       ↓
Final Annotation
       ↓
Dataset Export
       ↓
YOLO / COCO / OCR Dataset
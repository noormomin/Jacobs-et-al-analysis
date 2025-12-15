slice_cropping:
Isolates each individual heart slice from an image of multiple heart slices
input: folder name with images of heart slices (png)
output: folder of cropped heart slices such that each image (png) has 1 heart slice (this will be input into fibrosis_analysis)

fibrosis_analysis:
Analyzes % fibrosis of each heart slice (png) based on grayscale value of binarized pixels
input: folder name with all cropped images (output of slice_cropping), ensure each image (png) only has 1 heart slice
output: folder of masks (to ensure fibrosis is being considered correctly), csv of % fibrosis of each heart slice

fibrosis_analysis_high_resolution:
Analyzes % fibrosis of high resolution heart interstitium based on redness of pixels
input: folder name with all high resolution interstitium images
output: folder of masks (to ensure fibrosis is being considered correctly), csv of % fibrosis of each image
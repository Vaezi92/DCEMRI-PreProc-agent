#!/usr/bin/env python -W ignore

from argparse import ArgumentParser
from tempfile import mkdtemp
from shutil import copyfile, rmtree
from os.path import isfile
from uuid import uuid4
from copy import deepcopy
import nibabel as nib
from nipype.interfaces.ants import Registration, AverageImages
from math import floor

def dce_mri_motion_correction(input_file, output_file, output_xfm_name, tmp_folder, reference = None):
    assert isfile(input_file), "Input_file must be a NIftI image file!"
    nii = nib.load(input_file)
    assert isinstance(nii, (nib.nifti1.Nifti1Pair, nib.spatialimages.SpatialImage)), "Input_file must be a NIftI image file!"

    tmp = tmp_folder
    images = nib.funcs.four_to_three(nii)

    if reference is None:
        images[int(floor(len(images)/2))].to_filename(tmp + '/initref.nii')
        reference = tmp + '/initref.nii'
    elif isinstance(reference, (nib.nifti1.Nifti1Pair, nib.spatialimages.SpatialImage)):
        reference.to_filename(tmp + '/initref.nii')
        reference = tmp + '/initref.nii'
    elif isinstance(reference, (str)):
        r = nib.load(reference)
        r.to_filename(tmp + '/initref.nii')

    assert isfile(reference), "Reference must be None or a NIftI image file!"

    reg = Registration(
            dimension = 3,
			transforms = ['Rigid'],
			convergence_threshold = [1e-7],
			metric = ['MI'],
			metric_weight = [1.0],
			num_threads = 12,
			number_of_iterations = [[100, 100, 100, 100]],
			sampling_strategy = ['Regular'],
			sampling_percentage = [0.25],
			shrink_factors = [[8,4,2,1]],
			smoothing_sigmas = [[3,2,1,0]],
            sigma_units = ['vox'],
			transform_parameters = [(0.1,)],
			use_histogram_matching = False,
			winsorize_lower_quantile = 0.005,
			winsorize_upper_quantile = 0.995,
			output_warped_image = True,
			radius_or_number_of_bins = [32],
			convergence_window_size = [10],
            terminal_output = 'none',
            interpolation = 'BSpline'
			)

    reg_strs = []
    for img in images:
        out = tmp + '/' + str(uuid4())
        img.to_filename(out + '_inimg.nii')
        r = deepcopy(reg)
        r.inputs.fixed_image = reference
        r.inputs.moving_image = out + '_inimg.nii'
        r.inputs.output_transform_prefix = out + '_reg'
        r.inputs.output_warped_image = out + '_regimg.nii'
        r.run()
        reg_strs += [r.inputs.output_warped_image]

    avg = AverageImages(
        dimension = 3,
        output_average_image = tmp + '/meanref.nii',
        normalize = False,
        images = reg_strs,
        terminal_output = 'none'
        )
    avg.run()

    registered = []
    xfms = []
    for img in images:
        out = tmp + '/' + str(uuid4())
        img.to_filename(out + '_inimg.nii')
        r = deepcopy(reg)
        r.inputs.fixed_image = tmp + '/meanref.nii'
        r.inputs.moving_image = out + '_inimg.nii'
        r.inputs.output_transform_prefix = out + '_reg'
        r.inputs.output_warped_image = out + '_regimg.nii'
        r.run()
        registered += [nib.load(out + '_regimg.nii')]
        registered[-1].set_data_dtype(nii.get_data_dtype())
        xfms += [out + '_reg0Rigid.mat']

    nib.funcs.concat_images(registered).to_filename(output_file)
    if output_xfm_name is not None:
        for i, x in enumerate(xfms):
            copyfile(x, output_xfm_name + str(i).zfill(4) + '.mat')
    rmtree(tmp)


def main():
    parser = ArgumentParser(description='Motion correction of 4D volume.')
    parser.add_argument('i', metavar='input.nii', nargs=1, help='Input 4D NIfTI volume to be motion corrected.', type=str)
    parser.add_argument('o', metavar='output.nii', nargs=1, help='Output name of 4D NIfTI motion corrected volume.', type=str)
    parser.add_argument('-xfm', metavar='xfm_basename', nargs=1, help='Basename of ITK-transormation files. E.g. if xfm_basename is ''xfms'', dce_mri_motion_correction will output ITK-transform files to xfms00.mat, xfms01.mat, etc.', type=str)
    parser.add_argument('-ref', metavar='reference.nii', nargs=1, help='Reference 3D NIfTI volume. If not given, dce_mri_motion_correction will use the middle volume in input.', type=str)

    args = parser.parse_args()
    tmp_folder = mkdtemp();
    
    
    if args.xfm is not None:
        args.xfm = args.xfm[0]
    

    if args.ref is not None:
        args.ref = args.ref[0]

    try:
        dce_mri_motion_correction(args.i[0], args.o[0], args.xfm, tmp_folder, args.ref)
    except Exception as e:
        pass
        raise e
    finally:
        rmtree(tmp_folder, ignore_errors=True)


if __name__ == "__main__":
	main()

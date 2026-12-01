#!/usr/bin/env python -W ignore

from argparse import ArgumentParser
from os.path import exists
import nibabel as nib
from numpy import arccos, absolute, isnan, array
from scipy.ndimage.filters import gaussian_filter
from math import pi

def calc_B1(B1_file, output_file, RGs, FAs):
    if not exists(B1_file):
        return
                
    nii = nib.load(B1_file)
    images = nib.funcs.four_to_three(nii)
    FA1_img = images[0].get_data().astype(float)*101/RGs[0]
    FA2_img = images[1].get_data().astype(float)*101/RGs[1]
    delta_FA = FAs[1]-FAs[0]
    theta = arccos(FA2_img/(FA1_img+0.000001)/2)*180/pi
    B1 = absolute(theta)/delta_FA
    B1[isnan(B1)] = 0
    B1 = gaussian_filter(B1, 0.3/array(nii.header.get_zooms()[0:3]))
    B1map = nib.Nifti1Image(B1, nii.affine, nii.header)
    
    B1map.to_filename(output_file)
    return B1map


def main():
    parser = ArgumentParser(description='')
    parser.add_argument('i', metavar='input.nii', nargs=1, help='Double angle B1-measurements, 4D NIfTI volume.', type=str)
    parser.add_argument('o', metavar='output.nii', nargs=1, help='Output name for B1-map, 3D NIfTI volume', type=str)
    parser.add_argument('-rg', metavar='receiver_gains', nargs=2, help='Receiver gains for double angle experiment. Default: 101 101.', type=float, default=[101.,101.])
    parser.add_argument('-fa', metavar='flip_angles', nargs=2, help='Flip angles for double angle experiment. Default: 70 140.', type=float,  default=[70., 140])
    
    args = parser.parse_args()
    calc_B1(args.i[0], args.o[0], args.rg, args.fa)
            
if __name__ == "__main__":
	main()


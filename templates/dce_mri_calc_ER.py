#!/usr/bin/env python

from argparse import ArgumentParser
from os.path import exists
import nibabel as nib
from numpy import arange, mean

def calc_enhancement_ratio(DCE_file, baseline_file, phantom_file, output_file):
    print('hej')
    DCE = nib.load(DCE_file)
    baseline = nib.load(baseline_file)
    phantom = nib.load(phantom_file)
    
    ER = DCE.get_data().astype(float)
    B  = baseline.get_data().astype(float)
    P  = phantom.get_data()
    
    B = B/mean(B[P == 1])
    for i in arange(0,ER.shape[-1]):
        I = ER[:,:,:,i]
        I = I/mean(I[P == 1])
        ER[:,:,:,i] = (I-B)/B*100
        
    ER = nib.Nifti1Image(ER, DCE.affine)
        
    ER.to_filename(output_file)

def main():
    parser = ArgumentParser(description='')
    parser.add_argument('i', metavar='input.nii', nargs=1, help='DCE-time series, 4D NIfTI volume.', type=str)
    parser.add_argument('b', metavar='baseline.nii', nargs=1, help='Baseline image, 3D NIfTI volume.', type=str)
    parser.add_argument('ph', metavar='phantom.nii', nargs=1, help='Phantom mask, 3D NIfTI volume.', type=str)
    parser.add_argument('o', metavar='output.nii', nargs=1, help='Output name for ER-time series, 4D NIfTI volume', type=str)        
    
    args = parser.parse_args()
    calc_enhancement_ratio(args.i[0], args.b[0], args.ph[0], args.o[0])
            
if __name__ == "__main__":
	main()




	
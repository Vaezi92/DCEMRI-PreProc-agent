#!/usr/bin/env python -W ignore

from argparse import ArgumentParser
from os.path import exists
import nibabel as nib
from numpy import arange, array, zeros_like, squeeze, ones_like, vstack, sin, tan, log, dot #, arccos, absolute, isnan, 
from numpy.linalg import pinv
from math import pi

def calc_T1(T1_file, B1_file, RGs, FAs, TR = 15., output_file = None):
    
    if not exists(B1_file) or not exists(T1_file):
        return    
        
            
    TR = TR/1000
    FAs = FAs/180*pi
    nii = nib.load(T1_file)
    
    data = nii.get_data().astype(float)
    img_src = zeros_like(data)
    B1map = nib.load(B1_file).get_data().astype(float)
    T1map = zeros_like(B1map)
    
    for i in arange(img_src.shape[-1]):
        img_src[:,:,:,i] = data[:,:,:,i]*100/RGs[i]
        

    for i in arange(img_src.shape[0]):
        for j in arange(img_src.shape[1]):
            for k in arange(img_src.shape[2]):
                flipA = FAs*B1map[i,j,k]
                S_src = squeeze(img_src[i,j,k,:])
                Y1 = S_src/sin(flipA)
                X1 = S_src/tan(flipA)
                X1 = vstack((X1, ones_like(X1))) 
                S_fit = dot(pinv(X1).T, Y1.T)
                T1map[i,j,k] = -TR/log(S_fit[0])

    T1map[T1map > 10] = 10
    T1map[T1map < 0] = 0
    T1map = nib.Nifti1Image((T1map*1000), nii.affine, nii.header)
    T1map.set_data_dtype(nii.get_data_dtype())
    T1map.to_filename(output_file)
    

def main():
    parser = ArgumentParser(description='')
    parser.add_argument('i', metavar='input.nii', nargs=1, help='T1-measurement scans, 4D NIfTI volume.', type=str)
    parser.add_argument('b1', metavar='B1_map.nii', nargs=1, help='B1-map, 3D NIfTI volume.', type=str)
    parser.add_argument('o', metavar='output.nii', nargs=1, help='Output name for T1-map, 3D NIfTI volume', type=str)
    parser.add_argument('-rg', metavar='receiver_gains', nargs=6, help='Receiver gains for the T1-measurement scans. Default: -rg 90.5 90.5 90.5 90.5 90.5 90.5', type=float, default=[90.5, 90.5, 90.5, 90.5, 90.5, 90.5])
    parser.add_argument('-fa', metavar='flip_angles', nargs=6, help='Flip angles for the T1-measurement scans. Default: -fa 2 5 10 15 20 30', type=float, default=[2., 5, 10, 15, 20, 30])
    parser.add_argument('-tr', metavar='repetition_time', nargs=1, help='Repetition time for the T1-measurement scans (in milliseconds). Default: -tr 15', type=float, default=15.)
        
    
    args = parser.parse_args()
    calc_T1(args.i[0], args.b1[0], array(args.rg), array(args.fa), args.tr, args.o[0])
            
if __name__ == "__main__":
	main()




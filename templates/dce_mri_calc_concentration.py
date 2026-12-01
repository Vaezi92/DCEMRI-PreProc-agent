#!/usr/bin/env python -W ignore

from argparse import ArgumentParser
from os.path import exists
import nibabel as nib
from numpy import arange, zeros_like, cos, tan, log, dot, exp #, arccos, absolute, isnan, 
from math import pi

def calc_concentration(ER_file, T1_file, B1_file, Gd_conc_output_file, T1a_output_file, Gd_calib, TR, FA):
    if not exists(B1_file) or not exists(T1_file):
        return  
    ER = nib.load(ER_file)
    data = ER.get_data()
    T1 = nib.load(T1_file)
    T1t = T1.get_data().astype(float)*1e-3
    data = data.astype(float)/100.+1
    B1 = nib.load(B1_file).get_data().astype(float)

    eps = 1e-10
    FA = FA*pi/180
    TR = TR*1e-3
    T1a = zeros_like(data)
    Gd_conc  = zeros_like(data)
    for i in arange(0,data.shape[-1]):
        CKR = data[:,:,:,i]
        CK1=CKR*exp(TR/T1t)*(exp(TR/T1t)-1)
        CK2=exp(TR/T1t)*(exp(TR/T1t)-cos(B1*FA))
        CK3=CKR*cos(B1*FA)*(exp(TR/T1t)-1)
        CK4=(exp(TR/T1t)-cos(B1*FA))
        CK5=(CK1-CK2+eps)/(CK3-CK4+eps)
        T1c=-TR/log(CK5)      
        invT1a=1/T1t+1/T1c
        invT1c=1/T1c
        Gd_conc[:,:,:,i]=invT1c/Gd_calib
        T1a[:,:,:,i]=abs(1/invT1a)
    
    Gd_conc = nib.Nifti1Image(Gd_conc, ER.affine)
    T1a = nib.Nifti1Image(T1a, ER.affine)
    if Gd_conc_output_file is not None:
        Gd_conc.to_filename(Gd_conc_output_file[0])
    if T1a_output_file is not None:
        T1a.to_filename(T1a_output_file[0])    

def main():
    parser = ArgumentParser(description='')
    parser.add_argument('i', metavar='input.nii', nargs=1, help='ER-time series, 4D NIfTI volume.', type=str)
    parser.add_argument('t1', metavar='T1_map.nii', nargs=1, help='T1-map, 3D NIfTI volume.', type=str)
    parser.add_argument('b1', metavar='B1_map.nii', nargs=1, help='B1-map, 3D NIfTI volume.', type=str)
    parser.add_argument('o', metavar='output.nii', nargs=1, help='Output name for [Gd]-time series, 4D NIfTI volume', type=str)
    parser.add_argument('-T1a', metavar='T1a.nii', nargs=1, help='Output name for T1-time series, 4D NIfTI volume', type=str)
    parser.add_argument('-gdc', metavar='Gd_calib', nargs=1, help='Gd calibration constant. Default: -gdc 2.69', type=float, default=2.69)
    parser.add_argument('-fa', metavar='flip_angle', nargs=1, help='Flip angle for the ER-scans. Default: -fa 15', type=float, default=15.)
    parser.add_argument('-tr', metavar='repetition_time', nargs=1, help='Repetition time for the ER-scans Default: -tr 15', type=float, default=15.)
        
    
    args = parser.parse_args()
    calc_concentration(args.i[0], args.t1[0], args.b1[0], args.o, args.T1a, args.gdc, args.tr, args.fa)
            
if __name__ == "__main__":
	main()





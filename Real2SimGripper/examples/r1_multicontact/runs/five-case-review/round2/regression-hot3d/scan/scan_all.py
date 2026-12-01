import glob, json, sys
from multiprocessing import Pool
sys.path.insert(0,'/tmp/hot3d_reg')
from scan_tars import parse_tar

tars=sorted(glob.glob('/cto_studio/linzhengan/dataset/hot3d/train_aria/*.tar'))
print('n_tars',len(tars),flush=True)
if __name__=='__main__':
    with Pool(48) as p, open('/tmp/hot3d_reg/scan_results.jsonl','w') as out:
        for i,r in enumerate(p.imap_unordered(parse_tar,tars,chunksize=4)):
            out.write(json.dumps(r)+'\n')
            if (i+1)%100==0: print('done',i+1,flush=True)
    print('ALL DONE',flush=True)

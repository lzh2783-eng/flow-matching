# flow-matching
I will study flow matching methoery
生成数据：python train.py --signal s1 --mode pretrain --gen_fake_data --data_path ./data/s1_sim.npz --epochs 1
python train.py --signal s2 --mode pretrain --gen_fake_data --data_path ./data/s2_sim.npz --epochs 1

正式训练：python train.py --signal s1 --mode pretrain --data_path ./data/s1_sim.npz --epochs 50 --batch_size 4 --waveform_len 5000
python train.py --signal s2 --mode pretrain --data_path ./data/s2_sim.npz --epochs 50 --batch_size 4 --waveform_len 10000

可视化对比：python visualize_waveform.py --s1_ckpt ./checkpoints/s1_pretrain_best.pth --s2_ckpt ./checkpoints/s2_pretrain_best.pth --s1_len 5000 --s2_len 10000

--waveform_len 要和训练数据的实际波形长度一致，S1 用 5000，S2 用 10000，避免显存压力
--batch_size 4 是因为 50,000 点的波形显存占用较大，如果报显存不足可以改成 2
训练过程中每 10 个 epoch 会在 ./checkpoints/ 里自动保存波形预览图，不需要等训练完才能看效果

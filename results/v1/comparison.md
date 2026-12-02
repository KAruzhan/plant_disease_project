          experiment     model  augment     lr  batch_size  weight_decay  best_epoch  val_acc  val_macro_f1  test_acc  test_macro_f1
      e1_cnn_scratch small_cnn    False 0.0003          32        0.0001          24 0.995211      0.991961  0.995335       0.992638
      e2_cnn_augment small_cnn     True 0.0003          64        0.0001          16 0.996316      0.995361  0.993739       0.989240
e3_resnet18_finetune  resnet18     True 0.0003          64        0.0001          15 0.998527      0.998074  0.995826       0.991782
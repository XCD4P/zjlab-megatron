export ZCCL_LOG_LEVEL=${ZCCL_LOG_LEVEL:-info} #error
export ZCCL_COLL_TRACE=error
export ZCCL_TLS=ucp
export UCX_TLS=rc_v
export ZCCL_BIND_NICS=mlx5_bond_2:1@0#mlx5_bond_2:1@1#mlx5_bond_3:1@2#mlx5_bond_3:1@3#mlx5_bond_4:1@4#mlx5_bond_4:1@5#mlx5_bond_5:1@6#mlx5_bond_5:1@7
export LD_LIBRARY_PATH=/opt/xre-Linux-x86_64-5.0.21.20/so_debug:$LD_LIBRARY_PATH

source /opt/zccl/setvars.sh
import sys; sys.path.insert(0,'reprel/forge/proposer')
import grouped; grouped.patch()
import propose
if sys.argv[1]=='refine':
    import refine_proposal as rp
    rp.base_columns=propose.base_columns; rp.spec_columns=propose.spec_columns
    sys.exit(rp.main(sys.argv[2:]))
sys.exit(propose.main(sys.argv[1:]))

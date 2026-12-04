"""Check batched decision queues preserve depth-first order."""
from evaluation.codec_levelwise_padding_batched import update_stack


def main():
    stack=[[0,1,2,3]]
    assert update_stack(stack,False)==[0,1,2,3] and stack==[[2,3],[0,1]]
    assert update_stack(stack,True)==[0,1] and stack==[[2,3]]
    assert update_stack(stack,False)==[2,3] and stack==[[3],[2]]
    assert update_stack(stack,False)==[2] and stack==[[3]]
    print('Batched levelwise decision order checks passed.')


if __name__=='__main__': main()

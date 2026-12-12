// Reuse the V4.2 low-level feedback law and V4.3 calibrated bank.
#include "../b2w_v42/roll.cc"
static double mount_v(const mjData *d){
    auto R=d->xmat+9,v=d->qvel;
    return v[2]+.1198*(R[6]*v[4]-R[7]*v[3])+.1635*(R[7]*v[5]-R[8]*v[4]);
}
static void advance(const mjModel *m,mjData *d,const double *tgt,double *work=nullptr,const double *last=nullptr,int delay=0){
    for(int b=0;b<8;b++){
        auto q=d->qpos,v=d->qvel;
        const double *a=b<delay?last:tgt;
        for(int j=0;j<4;j++){
            for(int l=0;l<3;l++){
                int id=7+4*j+l;
                double vel=v[id-1],eff=l==2?320:200,ratio=vel/(l==2?14:23);
                d->ctrl[j+l*4]=clip((l?115:180)*(a[j+l*4]-q[id])-(l?3:4.5)*vel,-eff*clip(1+ratio,0,1),eff*clip(1-ratio,0,1));
            }
            d->ctrl[j+12]=clip(a[j+12]-v[9+4*j],-20,20);
        }
        mj_step(m,d);
        if(work){
            for(int i=0;i<16;i++) *work+=.0025*abs(d->actuator_force[i]*d->actuator_velocity[i]);
            double R[9];mju_quat2Mat(R,d->qpos+3);
            double vz=v[2]+.1198*(R[6]*v[4]-R[7]*v[3])+.1635*(R[7]*v[5]-R[8]*v[4]);
            double acc=(vz-work[1])*400;
            work[1]=vz;work[2]+=acc*acc/8;work[3]=max(work[3],abs(acc));
        }
    }
    mj_forward(m,d);
}
// x: Hz, stroke (m), differential gain, phase, unloading, lead, wheel gain,
// hip yaw gain, steering feedback, vertical gain, roll damping, leg damping.
extern "C" void stride(const double *base,const double *x,int pure,State *s,const mjData *d,
                       const mjModel *model,mjData *pred,double speed,double rate,double *tgt){
    auto fit=base+198,susp=fit+9;
    auto R=d->xmat+9;
    const double heading=atan2(R[3],R[0]),ref=s->ref,phase=s->phase;
    double b=smooth((abs(rate)-.16)/.17),c=smooth((abs(rate)-.47)/.24);
    auto mix=[&](const double *v,int n){return (1-b)*v[0]+b*((1-c)*v[n]+c*v[2*n]);};
    double k[66];
    for(int i=0;i<66;i++) k[i]=mix(base+i,66);
    k[0]=x[0];k[39]+=fit[4];k[23]+=mix(fit+5,1);k[24]+=fit[8];
    k[12]*=x[4];k[32]*=x[10];k[34]*=x[11];
    double lead=rate*(mix(fit,1)+fit[3]*(speed-.8)+x[5]);
    double err=remainder(ref-heading,2*M_PI);
    double steer=rate+clip(x[8]*err,-.35,.35);
    if(pure){
        // The only signed turn input below is the sagittal stride asymmetry.
        s->ref=heading;k[40]=0;k[41]=-k[42]*smooth(speed/.4);
        policy(k,s,d->qpos,d->qvel,R,speed,0,tgt);
        double mean=(tgt[12]+tgt[13]+tgt[14]+tgt[15])*.25;
        // Common wheel feedforward and speed feedback, identical for all four wheels.
        double vx=d->qvel[0]*R[0]+d->qvel[1]*R[3]+d->qvel[2]*R[6];
        mean+=speed*(x[5]+x[6]*abs(rate))+x[7]*(speed-vx);
        fill(tgt+12,tgt+16,clip(mean,-36,36));
    }else{
        s->ref=ref+lead;
        for(int i:{8,9,31,37,38,60,61}) k[i]*=x[7];
        for(int i:{16,17,18,19,62,63,64,65}) k[i]*=x[6];
        policy(k,s,d->qpos,d->qvel,R,speed,rate,tgt);
    }
    s->ref=ref+.02*rate;
    double diff=clip(x[2]*steer/max(.25,speed),-.88,.88);
    double stroke=x[1]*clip(speed/.8,0.,1.25)*(pure?1:s->amp);
    for(int j=0;j<4;j++){
        double side=j%2?-1:1,diag=side*(j<2?1:-1);
        // +/- stroke/2 along x using the local sagittal Jacobian of both 35 cm links.
        double dx=.5*stroke*(1-side*diff)*diag*sin(phase+x[3]);
        int i=8+4*j;
        double reach=.35*(cos(d->qpos[i])+cos(d->qpos[i]+d->qpos[i+1]));
        tgt[j+4]=clip(tgt[j+4]-dx/max(.30,reach),-.2600000047683716,2.0199999952316284);
    }
    copy(d->qpos,d->qpos+23,pred->qpos);
    copy(d->qvel,d->qvel+22,pred->qvel);
    fill(pred->qacc_warmstart,pred->qacc_warmstart+22,0.);
    advance(model,pred,tgt);
    double common=x[9]*susp[0]*(susp[1]*mount_v(d)-mount_v(pred));
    for(int j=0;j<4;j++){
        double u=common-susp[2]*pred->qvel[3]*(j%2?-1:1)+susp[3]*pred->qvel[4]*(j<2?1:-1);
        tgt[8+j]=clip(tgt[8+j]+clip((speed-.2)/.3,0,1)*clip(u,-.032,.032),-2.799999966621399,-.519999966621399);
    }
}
extern "C" void simulate(const mjModel *m,const mjModel *nom,const double *q0,const double *base,
                         const double *X,const double *cmd,double *out,int pure,int N,int T,int delay){
#pragma omp parallel num_threads(14)
{
    mjData *d=mj_makeData(m),*pred=mj_makeData(nom);
#pragma omp for schedule(dynamic)
    for(int i=0;i<N;i++){
        mj_resetData(m,d);mj_resetData(nom,pred);copy(q0,q0+23,d->qpos);mj_forward(m,d);
        State s;double prev[16]={};fill(prev+4,prev+8,.8799999952316284);fill(prev+8,prev+12,-1.659999966621399);
        for(int t=0;t<T;t++){
            double tgt[16],work[4]={0,mount_v(d),0,0},rate=cmd[2*t+1],speed=cmd[2*t];
            stride(base,X+i*12,pure,&s,d,nom,pred,speed,rate,tgt);
            advance(m,d,tgt,work,prev,delay);copy(tgt,tgt+16,prev);
            auto R=d->xmat+9,v=d->qvel,q=d->qpos,z=out+(i*T+t)*18;
            z[0]=q[0];z[1]=q[1];z[2]=q[2]+.1635*R[6]+.1198*R[8];z[3]=mount_v(d);
            z[4]=R[7];z[5]=R[6];z[6]=v[3]*R[6]+v[4]*R[7]+v[5]*R[8]-rate;
            z[7]=hypot(v[0],v[1])-speed;z[8]=remainder(s.ref-atan2(R[3],R[0]),2*M_PI);z[9]=work[0];z[16]=work[2];z[17]=work[3];
            z[10]=z[11]=0;
            for(int j=0;j<4;j++){
                auto p=d->geom_xpos+3*(24+j*12);
                z[12+j]=(p[0]-q[0])*R[0]+(p[1]-q[1])*R[3]+(p[2]-q[2])*R[6];
                z[10]+=abs(.1129*v[9+4*j]-speed+(j%2?-1:1)*rate*.24)*.25;
                z[11]+=max(0.,-v[9+4*j])*.25;
            }
            if(R[8]<.85||q[2]<.32){z[2]=0;for(int l=t+1;l<T;l++)copy(z,z+18,z+18*(l-t));break;}
        }
    }
    mj_deleteData(d);mj_deleteData(pred);
}
}

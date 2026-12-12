// 50 Hz feedback with a diagonal load cycle, 400 Hz B2-W actuator model.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <omp.h>
using namespace std;
static double clip(double x,double a,double b){return min(max(x,a),b);}
struct State {double phase=0,ref=0,amp=0,integ=0,lat=0,prev_v=0;};
extern "C" void policy(const double *k,State *st,const double* q,const double* v,const double* R,double speed,double rate,double *tgt){
    auto& S=*st;
    const double h=atan2(R[3],R[0]),wz=v[3]*R[6]+v[4]*R[7]+v[5]*R[8];
    double vx=v[0]*R[0]+v[1]*R[3]+v[2]*R[6],vy=v[0]*R[1]+v[1]*R[4]+v[2]*R[7],vz=v[0]*R[2]+v[1]*R[5]+v[2]*R[8];
    S.lat+=.052*(vy-S.lat);
    double err=remainder(S.ref-h,2*M_PI)-k[39]*S.lat;
    double u=clip(rate+clip(k[20]*err,-.30,.30),-1.18,1.18),w=clip(u/.75,-1.45,1.45);
    double gate=clip((abs(rate)+k[40]*abs(err)-k[41])/k[42],0,1);
    S.amp+=clip(gate-S.amp,-.06,.06);
    double a=S.amp, accel=(speed-S.prev_v)*50;
    S.integ=clip(S.integ+.02*(speed-vx),-.16,.16);
    double drive=speed/.1129+k[35]*(speed-vx)+k[21]*S.integ+k[43]*accel;
    double ptr=k[44]*accel,lean=k[45]*speed*rate;
    for(int j=0;j<4;j++){
        int id=7+4*j;
        double side=j%2?-1:1,end=j<2?1:-1,s=side*end*sin(S.phase),c=side*end*cos(S.phase);
        double hip=side*(k[1]+a*(k[24]+k[6]*s+k[7]*c))+end*w*(k[8]*c+k[9]*s+k[37]*2*s*c+k[38]*(c*c-s*s))-k[28]*q[id]+k[29]*(R[7]+lean)+end*clip(k[31]*(wz-u),-.105,.105)+k[36]*vy+k[30]*S.lat;
        double thigh=k[2]+end*k[4]+a*(k[22]+k[10]*s+k[11]*c)-k[27]*(q[id+1]+.5*q[id+2]-.05)+k[46]*side*w+ptr;
        double calf=k[3]+end*k[5]+a*(k[23]+k[12]*s+k[13]*c+k[14]*2*s*c+k[15]*(c*c-s*s))-k[26]*side*(R[7]+lean)-k[25]*end*R[6]-k[32]*side*v[3]+k[33]*end*v[4]-k[34]*vz+k[47]*end*accel;
        // Shared and differential harmonics coordinate the roll and yaw moments near touchdown.
        double s2=2*s*c,c2=c*c-s*s,fast=clip(abs(rate)/.8,0,1);
        calf+=a*((1-fast)*(k[50]*s+k[51]*c)+end*(k[52]*s2+k[53]*c2)
              +k[54]*(3*s-4*s*s*s)+k[55]*(4*c*c*c-3*c)+side*w*(k[56]*s2+k[57]*c2));
        hip+=a*(side*(1-fast)*(k[58]*s+k[59]*c)+end*w*(k[60]*s2+k[61]*c2));
        double wheel=drive-side*(w*(k[16]+k[17]*s+k[18]*c)+k[19]*(u-wz))+k[48]*(speed-side*.27*rate-.1129*v[id+2])+k[49]*end
                 +w*(side*(k[62]*s2+k[63]*c2)+end*(k[64]*s+k[65]*c));
        tgt[j]=clip(hip,-.36,.36);tgt[j+4]=.8799999952316284+clip(thigh,-1.14,1.14);tgt[j+8]=-1.659999966621399+clip(calf,-1.14,1.14);tgt[j+12]=clip(wheel,-36,36);
    }
    S.phase+=.02*2*M_PI*k[0];S.ref+=.02*rate;S.prev_v=speed;
}
// One continuous clock and heading reference across the three operating ranges.
static double smooth(double x){
    x=clip(x,0,1);
    return x*x*x*(10+x*(6*x-15));
}
extern "C" void turn(const double* bank,const double* fit,State* st,const double* q,const double* v,const double* R,double speed,double rate,double* tgt){
    double b=smooth((abs(rate)-.16)/.17),c=smooth((abs(rate)-.47)/.24);
    auto mix=[&](const double* x,int stride){return (1-b)*x[0]+b*((1-c)*x[stride]+c*x[2*stride]);};
    double k[66];
    for(int i=0;i<66;i++)k[i]=mix(bank+i,66);
    double lead=rate*(mix(fit,1)+fit[3]*(speed-.8));
    k[39]+=fit[4];k[23]+=mix(fit+5,1);k[24]+=fit[8];
    const double heading=st->ref;
    st->ref+=lead;
    policy(k,st,q,v,R,speed,rate,tgt);
    st->ref=heading+.02*rate;
}
extern "C" void batch(const mjModel* m,const double *init,const double* X,const double* cmd,double *out,const double* bank,int banks,int N,int T,int nthread){
#pragma omp parallel num_threads(nthread)
{
  mjData *d=mj_makeData(m);
#pragma omp for schedule(dynamic)
  for(int i=0;i<N;++i){
    mj_resetData(m,d);copy(init,init+23,d->qpos);mj_forward(m,d);
    State S;
    for(int t=0;t<T;t++){
      auto q=d->qpos,v=d->qvel,R=d->xmat+9;
      auto z=out+(i*T+t)*32;
      double tgt[16],speed=cmd[(i*T+t)*2],rate=cmd[(i*T+t)*2+1];
      if(bank)turn(bank+(banks?198*i:0),X+9*i,&S,q,v,R,speed,rate,tgt);
      else policy(X+66*i,&S,q,v,R,speed,rate,tgt);
      for(int b=0;b<8;b++){
        for(int j=0;j<4;j++){
          for(int l=0;l<3;l++){
            int id=7+4*j+l;
            double vel=v[id-1],eff=l==2?320:200,ratio=vel/(l==2?14:23);
            d->ctrl[j+l*4]=clip((l?115:180)*(tgt[j+l*4]-q[id])-(l?3:4.5)*vel,-eff*clip(1+ratio,0,1),eff*clip(1-ratio,0,1));
          }
          d->ctrl[j+12]=clip(tgt[j+12]-v[9+4*j],-20,20);
        }
        mj_step(m,d);
      }
      mj_forward(m,d);
      double vx=v[0]*R[0]+v[1]*R[3]+v[2]*R[6],vy=v[0]*R[1]+v[1]*R[4]+v[2]*R[7];
      z[0]=remainder(atan2(R[3],R[0])-S.ref,2*M_PI);z[1]=v[3]*R[6]+v[4]*R[7]+v[5]*R[8]-rate;
      z[2]=vx-speed;z[3]=vy;z[4]=q[2];z[5]=v[2]+.1198*(R[6]*v[4]-R[7]*v[3])+.1635*(R[7]*v[5]-R[8]*v[4]);
      z[6]=R[7];z[7]=R[6];z[8]=v[3];z[9]=v[4];z[10]=q[0];z[11]=q[1];
      for(int j=0;j<4;j++){
        int gid=24+12*j; double axis=d->geom_xmat[gid*9+8];auto p=d->geom_xpos+3*gid;
        z[12+j]=max(0.,p[2]-.1129*sqrt(max(1.e-6,1-axis*axis))-.025*abs(axis));
        z[16+j]=(p[0]-q[0])*R[0]+(p[1]-q[1])*R[3]+(p[2]-q[2])*R[6];
        z[20+j]=(p[0]-q[0])*R[1]+(p[1]-q[1])*R[4]+(p[2]-q[2])*R[7];
        z[24+j]=v[9+4*j]*.1129;
        z[28+j]=q[7+4*j];
      }
      if(R[8]<.89 || q[2]<.32 || abs(z[0])>1.25){
        z[4]=0;for(int t1=t+1;t1<T;t1++)copy(z,z+32,z+(t1-t)*32);break;}
    }
  }
  mj_deleteData(d);
}
}

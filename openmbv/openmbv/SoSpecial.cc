#include <config.h>
#include "SoSpecial.h"

namespace OpenMBVGUI {

SO_NODE_SOURCE(SepNoPickNoBBox);

void SepNoPickNoBBox::initClass()
{
  SO_NODE_INIT_CLASS(SepNoPickNoBBox, SoSeparator, "SoSeparator");
}

SepNoPickNoBBox::SepNoPickNoBBox()
{
  SO_NODE_CONSTRUCTOR(SepNoPickNoBBox);
  SO_NODE_ADD_FIELD(skipBBox, (TRUE));
  SO_NODE_ADD_FIELD(skipPick, (TRUE));
}

void SepNoPickNoBBox::rayPick(SoRayPickAction *action) {
  if(skipPick.getValue())
    return;
  SoSeparator::rayPick(action);
}

void SepNoPickNoBBox::getBoundingBox(SoGetBoundingBoxAction *action) {
  if(skipBBox.getValue())
    return;
  SoSeparator::getBoundingBox(action);
}



SO_NODE_SOURCE(SepNoPick);

void SepNoPick::initClass()
{
  SO_NODE_INIT_CLASS(SepNoPick, SoSeparator, "SoSeparator");
}

SepNoPick::SepNoPick()
{
  SO_NODE_CONSTRUCTOR(SepNoPick);
}



SO_NODE_SOURCE(SepNoBBoxForCalls);

int SepNoBBoxForCalls::call = 0;
std::set<SepNoBBoxForCalls*> SepNoBBoxForCalls::element;

void SepNoBBoxForCalls::initClass()
{
  SO_NODE_INIT_CLASS(SepNoBBoxForCalls, SoSeparator, "SoSeparator");
}

SepNoBBoxForCalls::SepNoBBoxForCalls()
{
  SO_NODE_CONSTRUCTOR(SepNoBBoxForCalls);
  SO_NODE_ADD_EMPTY_MFIELD(skipCalls);
  // register this node
  element.insert(this);
}

SepNoBBoxForCalls::~SepNoBBoxForCalls() {
  // deregister this node
  element.erase(this);
}

void SepNoBBoxForCalls::setCall(int c) {
  // noop when the call-type is not changed
  if(call == c)
    return;
  // set new call-type
  call = c;
  // notify all SepNoBBoxForCalls nodes for this change
  for(auto e : element)
    e->touch();
}

void SepNoBBoxForCalls::getBoundingBox(SoGetBoundingBoxAction *action) {
  // skip bbox if the current call-type is listed in skipCalls
  for(int i=0; i<skipCalls.getNum(); ++i)
    if(skipCalls[i] == call)
      return;
  SoSeparator::getBoundingBox(action);
}



SO_NODE_SOURCE(BaseColorHeavyOverride);

void BaseColorHeavyOverride::initClass()
{
  SO_NODE_INIT_CLASS(BaseColorHeavyOverride, SoBaseColor, "SoBaseColor");
}

BaseColorHeavyOverride::BaseColorHeavyOverride()
{
  SO_NODE_CONSTRUCTOR(BaseColorHeavyOverride);
}

}
